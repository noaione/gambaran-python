//! The bits of dav1d that need more than a bare call.
//!
//! The c library is called through `dav1d-sys` directly; this module only
//! holds what a caller has to remember across calls: the decoder's context and
//! the input it kept, the picture reference that has to be released, and the
//! allocator that writes each decoded picture straight into our plane buffers.

use std::{
    ffi::{c_int, c_void},
    mem,
    ops::Deref,
    ptr::{self, NonNull},
    slice,
};

use dav1d_sys::{
    DAV1D_ERR_AGAIN, DAV1D_ERR_INVAL, DAV1D_ERR_NOMEM, DAV1D_ERR_NOPROTOOPT,
    DAV1D_PIXEL_LAYOUT_I400, DAV1D_PIXEL_LAYOUT_I420, DAV1D_PIXEL_LAYOUT_I444, Dav1dContext,
    Dav1dData, Dav1dPicture, Dav1dPixelLayout, Dav1dSettings, dav1d_close, dav1d_data_unref,
    dav1d_data_wrap, dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};

/// `DAV1D_PICTURE_ALIGNMENT`, which the allocator has to keep.
const ALIGNMENT: usize = 64;

/// The message a dav1d error code stands for.
pub(crate) fn message(code: c_int) -> String {
    match code {
        DAV1D_ERR_AGAIN => "Try again".into(),
        DAV1D_ERR_INVAL => "Invalid argument".into(),
        DAV1D_ERR_NOMEM => "Not enough memory available".into(),
        DAV1D_ERR_NOPROTOOPT => "Unsupported bitstream".into(),
        other => format!("Unknown error {other}"),
    }
}

/// A dav1d decoder, closed when it goes away.
pub(crate) struct Decoder {
    context: NonNull<Dav1dContext>,
    /// Input the decoder kept from a submission, to hand back on the next one.
    pending: Option<Dav1dData>,
}

impl Decoder {
    pub(crate) fn open(settings: &Dav1dSettings) -> Result<Self, c_int> {
        let mut context = ptr::null_mut();
        let code = unsafe { dav1d_open(&mut context, settings) };
        if code < 0 {
            return Err(code);
        }
        let context = NonNull::new(context).ok_or(code)?;
        Ok(Self {
            context,
            pending: None,
        })
    }

    /// Hands the decoder one coded item.
    pub(crate) fn send_data(&mut self, buf: Vec<u8>) -> Result<(), c_int> {
        assert!(
            self.pending.is_none(),
            "the pending input has to be submitted first"
        );
        let cookie = Box::into_raw(Box::new(buf)).cast::<c_void>();
        // The box does not move, so the buffer keeps the address the reference
        // released by `release_data` will see.
        let slice = unsafe { (&*(cookie as *const Vec<u8>)).as_slice() };
        let mut data: Dav1dData = unsafe { mem::zeroed() };
        let code = unsafe {
            dav1d_data_wrap(
                &mut data,
                slice.as_ptr(),
                slice.len(),
                Some(release_data),
                cookie,
            )
        };
        if code < 0 {
            // The wrapper did not take the cookie, so the box is still ours.
            drop(unsafe { Box::from_raw(cookie.cast::<Vec<u8>>()) });
            return Err(code);
        }
        self.submit(data)
    }

    /// Hands the decoder the input it kept the last time.
    pub(crate) fn send_pending_data(&mut self) -> Result<(), c_int> {
        match self.pending.take() {
            Some(data) => self.submit(data),
            None => Ok(()),
        }
    }

    fn submit(&mut self, mut data: Dav1dData) -> Result<(), c_int> {
        let code = unsafe { dav1d_send_data(self.context.as_ptr(), &mut data) };
        if code < 0 {
            if code == DAV1D_ERR_AGAIN {
                self.pending = Some(data);
            } else {
                unsafe { dav1d_data_unref(&mut data) };
            }
            return Err(code);
        }
        // A submission that left bytes behind took the rest of the item and
        // wants to be drained before it can take more.
        if data.sz > 0 {
            self.pending = Some(data);
            return Err(DAV1D_ERR_AGAIN);
        }
        Ok(())
    }

    /// The next decoded picture, if one is ready.
    pub(crate) fn get_picture(&mut self) -> Result<Picture, c_int> {
        let mut raw: Dav1dPicture = unsafe { mem::zeroed() };
        let code = unsafe { dav1d_get_picture(self.context.as_ptr(), &mut raw) };
        if code < 0 {
            return Err(code);
        }
        Ok(Picture { raw })
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe {
            if let Some(mut data) = self.pending.take() {
                dav1d_data_unref(&mut data);
            }
            let mut context = self.context.as_ptr();
            dav1d_close(&mut context);
        }
    }
}

// The context has no thread affinity beyond the calls made on it, which is what
// dav1d's own wrapper asserts too.
unsafe impl Send for Decoder {}

unsafe extern "C" fn release_data(_buf: *const u8, cookie: *mut c_void) {
    drop(unsafe { Box::from_raw(cookie.cast::<Vec<u8>>()) });
}

/// A decoded picture, released when it goes away.
#[derive(Debug)]
pub(crate) struct Picture {
    raw: Dav1dPicture,
}

impl Deref for Picture {
    type Target = Dav1dPicture;

    fn deref(&self) -> &Dav1dPicture {
        &self.raw
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        unsafe { dav1d_picture_unref(&mut self.raw) };
    }
}

impl Picture {
    /// Bits per component the picture was coded at.
    pub(crate) fn bits_per_component(&self) -> Option<usize> {
        if self.raw.seq_hdr.is_null() {
            return None;
        }
        match unsafe { (*self.raw.seq_hdr).hbd } {
            0 => Some(8),
            1 => Some(10),
            2 => Some(12),
            _ => None,
        }
    }

    /// The rows of `plane` (0 is luma, 1 and 2 are chroma), with the padding
    /// dav1d wrote around them.
    pub(crate) fn plane(&self, plane: usize) -> &[u8] {
        let height = plane_height(self.raw.p.layout, self.raw.p.h.max(0) as usize, plane);
        let stride = plane_stride(&self.raw, plane);
        let data = self.raw.data[plane];
        if height == 0 || stride == 0 || data.is_null() {
            return &[];
        }
        unsafe { slice::from_raw_parts(data.cast::<u8>(), stride * height) }
    }

    /// Takes the buffers the allocator handed out, one per plane, still laid
    /// out the way dav1d wrote them.
    ///
    /// `None` if the picture was not allocated here. Only call it once the
    /// decoder that produced the picture is gone: it keeps pictures as
    /// reference frames and reads their buffers for later frames, so taking
    /// them from a decoder that is still sequencing frames corrupts them.
    pub(crate) fn take_buffers(&mut self) -> Option<Vec<PlaneBuffer>> {
        let allocation = self.raw.allocator_data.cast::<Allocation>();
        if allocation.is_null() {
            return None;
        }
        // The release callback frees the allocation itself when the picture is
        // unref'd; the planes are taken out of it and left empty.
        let allocation = unsafe { &mut *allocation };
        let count = if self.raw.p.layout == DAV1D_PIXEL_LAYOUT_I400 {
            1
        } else {
            3
        };
        Some(
            allocation.planes[..count]
                .iter_mut()
                .map(mem::take)
                .collect(),
        )
    }
}

/// Height of plane `plane` (0 is luma) of a `height`-tall picture in `layout`.
fn plane_height(layout: Dav1dPixelLayout, height: usize, plane: usize) -> usize {
    if plane == 0 {
        return height;
    }
    match layout {
        DAV1D_PIXEL_LAYOUT_I400 => 0,
        DAV1D_PIXEL_LAYOUT_I420 => height.div_ceil(2),
        _ => height,
    }
}

/// Bytes between two rows of `plane`.
fn plane_stride(picture: &Dav1dPicture, plane: usize) -> usize {
    picture.stride[usize::from(plane != 0)].unsigned_abs()
}

/// One plane's buffer, laid out with the stride dav1d wrote it in.
#[derive(Default)]
pub(crate) struct PlaneBuffer {
    data: Vec<u8>,
    /// Where the first row starts in `data`, so the pointer is aligned.
    offset: usize,
    stride: usize,
}

impl PlaneBuffer {
    fn allocate(size: usize, stride: usize) -> Option<Self> {
        // The data pointer has to be aligned and the area padded by the
        // alignment on top of what the stride covers.
        let total = size.checked_add(2 * ALIGNMENT)?;
        let mut data = Vec::new();
        data.try_reserve_exact(total).ok()?;
        data.resize(total, 0);
        let base = data.as_ptr() as usize;
        let offset = (ALIGNMENT - base % ALIGNMENT) % ALIGNMENT;
        Some(Self {
            data,
            offset,
            stride,
        })
    }

    fn start(&self) -> *mut u8 {
        unsafe { self.data.as_ptr().add(self.offset).cast_mut() }
    }

    /// Moves the rows to the front of the allocation, tightly packed.
    pub(crate) fn tighten(mut self, row_bytes: usize, height: usize) -> Vec<u8> {
        let stride = self.stride;
        let offset = self.offset;
        if stride != row_bytes || offset != 0 {
            for y in 0..height {
                let from = offset + y * stride;
                let to = y * row_bytes;
                if from != to {
                    self.data.copy_within(from..from + row_bytes, to);
                }
            }
        }
        self.data.truncate(row_bytes * height);
        self.data
    }
}

/// Everything one decoded picture is allocated in.
struct Allocation {
    planes: [PlaneBuffer; 3],
}

impl Allocation {
    fn new(width: usize, height: usize, layout: Dav1dPixelLayout, bytes: usize) -> Option<Self> {
        let aligned_width = (width + 127) & !127;
        let aligned_height = (height + 127) & !127;
        let has_chroma = layout != DAV1D_PIXEL_LAYOUT_I400;
        let subsampled_vertical = layout == DAV1D_PIXEL_LAYOUT_I420;
        let subsampled_horizontal = layout != DAV1D_PIXEL_LAYOUT_I444;
        let mut luma_stride = aligned_width * bytes;
        let mut chroma_stride = if has_chroma {
            if subsampled_horizontal {
                luma_stride / 2
            } else {
                luma_stride
            }
        } else {
            0
        };
        // Strides that are a multiple of 1024 map the rows of a superblock onto
        // the same cache set; dav1d's own allocator pads those by the alignment.
        if luma_stride & 1023 == 0 {
            luma_stride += ALIGNMENT;
        }
        if has_chroma && chroma_stride & 1023 == 0 {
            chroma_stride += ALIGNMENT;
        }
        let luma_size = luma_stride.checked_mul(aligned_height)?;
        let chroma_height = if subsampled_vertical {
            aligned_height / 2
        } else {
            aligned_height
        };
        let chroma_size = chroma_stride.checked_mul(chroma_height)?;
        let mut planes = [
            PlaneBuffer::allocate(luma_size, luma_stride)?,
            PlaneBuffer::default(),
            PlaneBuffer::default(),
        ];
        if has_chroma {
            planes[1] = PlaneBuffer::allocate(chroma_size, chroma_stride)?;
            planes[2] = PlaneBuffer::allocate(chroma_size, chroma_stride)?;
        }
        Some(Self { planes })
    }
}

pub(crate) unsafe extern "C" fn alloc_picture(
    picture: *mut Dav1dPicture,
    _cookie: *mut c_void,
) -> c_int {
    let picture = unsafe { &mut *picture };
    let width = picture.p.w.max(0) as usize;
    let height = picture.p.h.max(0) as usize;
    let bytes = if picture.p.bpc > 8 { 2 } else { 1 };
    let Some(allocation) = Allocation::new(width, height, picture.p.layout, bytes) else {
        return DAV1D_ERR_NOMEM;
    };
    picture.data[0] = allocation.planes[0].start().cast();
    picture.stride[0] = allocation.planes[0].stride as isize;
    picture.data[1] = ptr::null_mut();
    picture.data[2] = ptr::null_mut();
    picture.stride[1] = 0;
    if picture.p.layout != DAV1D_PIXEL_LAYOUT_I400 {
        picture.data[1] = allocation.planes[1].start().cast();
        picture.data[2] = allocation.planes[2].start().cast();
        picture.stride[1] = allocation.planes[1].stride as isize;
    }
    picture.allocator_data = Box::into_raw(Box::new(allocation)).cast();
    0
}

pub(crate) unsafe extern "C" fn release_picture(picture: *mut Dav1dPicture, _cookie: *mut c_void) {
    let allocation = unsafe { (*picture).allocator_data.cast::<Allocation>() };
    if !allocation.is_null() {
        drop(unsafe { Box::from_raw(allocation) });
    }
}
