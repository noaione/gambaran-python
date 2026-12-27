//! The bits of rav1d that need more than a bare call.
//!
//! `rav1d` exposes the same C-style entry points as `dav1d-sys`, so this
//! module mirrors [`super::dav1d`]: the decoder's context and the input it
//! kept, the picture reference that has to be released, and the allocator that
//! writes each decoded picture straight into our plane buffers.

use std::{
    ffi::{c_int, c_void},
    mem,
    ptr::NonNull,
    slice,
};

use rav1d::{
    Dav1dResult,
    include::dav1d::{
        data::Dav1dData,
        dav1d::{Dav1dContext, Dav1dSettings},
        headers::{
            DAV1D_PIXEL_LAYOUT_I400, DAV1D_PIXEL_LAYOUT_I420, DAV1D_PIXEL_LAYOUT_I422,
            DAV1D_PIXEL_LAYOUT_I444, Dav1dPixelLayout,
        },
        picture::{Dav1dPicAllocator, Dav1dPicture},
    },
    src::{
        lib::{
            dav1d_close, dav1d_data_unref, dav1d_data_wrap, dav1d_default_settings, dav1d_flush,
            dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
        },
        send_sync_non_null::SendSyncNonNull,
    },
};

use super::{Allocation, PlaneBuffer};
use crate::formats::coded::PlanarLayout;

// Negative errno codes matching `rav1d`'s `Rav1dError` -> `Dav1dResult`.
pub(crate) const ERR_AGAIN: c_int = -(libc_const::EAGAIN);
const ERR_INVAL: c_int = -(libc_const::EINVAL);
const ERR_NOMEM: c_int = -(libc_const::ENOMEM);
pub(crate) const ERR_NOPROTOOPT: c_int = -(libc_const::ENOPROTOOPT);

mod libc_const {
    // Use `rav1d`'s own error values via `Dav1dResult::from(Rav1dResult)` so we
    // don't need a direct `libc` dependency here.
    use std::ffi::c_int;

    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    pub(super) const EAGAIN: c_int = 35;
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    pub(super) const ENOPROTOOPT: c_int = 42;

    #[cfg(target_os = "linux")]
    pub(super) const EAGAIN: c_int = 11;
    #[cfg(target_os = "linux")]
    pub(super) const ENOPROTOOPT: c_int = 92;

    #[cfg(target_os = "windows")]
    pub(super) const EAGAIN: c_int = 11;
    #[cfg(target_os = "windows")]
    pub(super) const ENOPROTOOPT: c_int = 123;

    pub(super) const EINVAL: c_int = 22;
    pub(super) const ENOMEM: c_int = 12;
}

/// The message a rav1d error code stands for.
pub(crate) fn message(code: c_int) -> String {
    match code {
        ERR_AGAIN => "Try again".into(),
        ERR_INVAL => "Invalid argument".into(),
        ERR_NOMEM => "Not enough memory available".into(),
        ERR_NOPROTOOPT => "Unsupported bitstream".into(),
        other => format!("Unknown error {other}"),
    }
}

/// Maps the decoder's layout onto the shared planar layout.
fn planar_layout(layout: Dav1dPixelLayout) -> PlanarLayout {
    match layout {
        DAV1D_PIXEL_LAYOUT_I400 => PlanarLayout::I400,
        DAV1D_PIXEL_LAYOUT_I420 => PlanarLayout::I420,
        DAV1D_PIXEL_LAYOUT_I422 => PlanarLayout::I422,
        DAV1D_PIXEL_LAYOUT_I444 => PlanarLayout::I444,
        _ => unreachable!("rav1d returned an unknown pixel layout"),
    }
}

/// A rav1d decoder, closed when it goes away.
pub(crate) struct Decoder {
    context: Dav1dContext,
    /// Input the decoder kept from a submission, to hand back on the next one.
    pending: Option<Dav1dData>,
}

impl Decoder {
    pub(crate) fn open(threads: Option<usize>) -> Result<Self, c_int> {
        let mut settings: Dav1dSettings = unsafe { mem::zeroed() };
        unsafe { dav1d_default_settings(NonNull::from(&mut settings)) };
        settings.max_frame_delay = 1;
        if let Some(threads) = threads {
            settings.n_threads = threads as c_int;
        }
        settings.allocator = Dav1dPicAllocator {
            cookie: None,
            alloc_picture_callback: Some(alloc_picture),
            release_picture_callback: Some(release_picture),
        };
        let mut context = None;
        let code = unsafe { dav1d_open(NonNull::new(&mut context), NonNull::new(&mut settings)) }.0;
        if code < 0 {
            return Err(code);
        }
        let context = context.ok_or(code)?;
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
        if buf.is_empty() {
            return Err(ERR_INVAL);
        }
        let cookie = SendSyncNonNull::from_box(Box::new(buf)).cast::<c_void>();
        // The box does not move, so the buffer keeps the address the reference
        // released by `release_data` will see.
        let slice = unsafe { (*cookie.cast::<Vec<u8>>().as_ptr().as_ptr()).as_slice() };
        let mut data = Dav1dData::default();
        let code = unsafe {
            dav1d_data_wrap(
                NonNull::new(&mut data),
                NonNull::new(slice.as_ptr().cast_mut()),
                slice.len(),
                Some(release_data),
                Some(cookie),
            )
        }
        .0;
        if code < 0 {
            // The wrapper did not take the cookie, so the box is still ours.
            drop(unsafe { cookie.cast::<Vec<u8>>().into_box() });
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
        let code = unsafe { dav1d_send_data(Some(self.context), NonNull::new(&mut data)) }.0;
        if code < 0 {
            if code == ERR_AGAIN {
                self.pending = Some(data);
            } else {
                unsafe { dav1d_data_unref(NonNull::new(&mut data)) };
            }
            return Err(code);
        }
        // A submission that left bytes behind took the rest of the item and
        // wants to be drained before it can take more.
        if data.sz > 0 {
            self.pending = Some(data);
            return Err(ERR_AGAIN);
        }
        Ok(())
    }

    /// Resets the decoder so another independent item can reuse its threads.
    pub(crate) fn flush(&mut self) {
        if let Some(mut data) = self.pending.take() {
            unsafe { dav1d_data_unref(NonNull::new(&mut data)) };
        }
        unsafe { dav1d_flush(self.context) };
    }

    /// The next decoded picture, if one is ready.
    pub(crate) fn get_picture(&mut self) -> Result<Picture, c_int> {
        let mut raw = Dav1dPicture::default();
        let code = unsafe { dav1d_get_picture(Some(self.context), NonNull::new(&mut raw)) }.0;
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
                dav1d_data_unref(NonNull::new(&mut data));
            }
            let mut context = Some(self.context);
            dav1d_close(NonNull::new(&mut context));
        }
    }
}

unsafe impl Send for Decoder {}

unsafe extern "C" fn release_data(_buf: *const u8, cookie: Option<SendSyncNonNull<c_void>>) {
    if let Some(cookie) = cookie {
        drop(unsafe { cookie.cast::<Vec<u8>>().into_box() });
    }
}

/// A decoded picture, released when it goes away.
pub(crate) struct Picture {
    raw: Dav1dPicture,
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Picture")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("layout", &self.layout())
            .finish()
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        unsafe { dav1d_picture_unref(NonNull::new(&mut self.raw)) };
    }
}

impl Picture {
    pub(crate) fn width(&self) -> usize {
        self.raw.p.w.max(0) as usize
    }

    pub(crate) fn height(&self) -> usize {
        self.raw.p.h.max(0) as usize
    }

    pub(crate) fn layout(&self) -> PlanarLayout {
        planar_layout(self.raw.p.layout)
    }

    pub(crate) fn stride(&self, plane: usize) -> usize {
        plane_stride(&self.raw, plane)
    }

    /// Bits per component the picture was coded at.
    pub(crate) fn bits_per_component(&self) -> Option<usize> {
        let seq_hdr = self.raw.seq_hdr?;
        match unsafe { (*seq_hdr.as_ptr()).hbd } {
            0 => Some(8),
            1 => Some(10),
            2 => Some(12),
            _ => None,
        }
    }

    /// The rows of `plane` (0 is luma, 1 and 2 are chroma), with the padding
    /// rav1d wrote around them.
    pub(crate) fn plane(&self, plane: usize) -> &[u8] {
        let height = plane_height(self.raw.p.layout, self.raw.p.h.max(0) as usize, plane);
        let stride = plane_stride(&self.raw, plane);
        let Some(data) = self.raw.data[plane] else {
            return &[];
        };
        if height == 0 || stride == 0 {
            return &[];
        }
        unsafe { slice::from_raw_parts(data.as_ptr().cast::<u8>(), stride * height) }
    }

    /// Takes the buffers the allocator handed out, one per plane, still laid
    /// out the way rav1d wrote them.
    ///
    /// `None` if the picture was not allocated here. Only call it once the
    /// decoder that produced the picture is gone: it keeps pictures as
    /// reference frames and reads their buffers for later frames, so taking
    /// them from a decoder that is still sequencing frames corrupts them.
    pub(crate) fn take_buffers(&mut self) -> Option<Vec<PlaneBuffer>> {
        let allocation = self.raw.allocator_data?;
        // The release callback frees the allocation itself when the picture is
        // unref'd; the planes are taken out of it and left empty.
        let allocation = unsafe { &mut *allocation.cast::<Allocation>().as_ptr().as_ptr() };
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

unsafe extern "C" fn alloc_picture(
    picture: *mut Dav1dPicture,
    _cookie: Option<SendSyncNonNull<c_void>>,
) -> Dav1dResult {
    let picture = unsafe { &mut *picture };
    let width = picture.p.w.max(0) as usize;
    let height = picture.p.h.max(0) as usize;
    let bytes = if picture.p.bpc > 8 { 2 } else { 1 };
    let Some(allocation) = Allocation::new(width, height, planar_layout(picture.p.layout), bytes)
    else {
        return Dav1dResult(ERR_NOMEM);
    };
    picture.data[0] = NonNull::new(allocation.planes[0].start().cast());
    picture.stride[0] = allocation.planes[0].stride as isize;
    picture.data[1] = None;
    picture.data[2] = None;
    picture.stride[1] = 0;
    if picture.p.layout != DAV1D_PIXEL_LAYOUT_I400 {
        picture.data[1] = NonNull::new(allocation.planes[1].start().cast());
        picture.data[2] = NonNull::new(allocation.planes[2].start().cast());
        picture.stride[1] = allocation.planes[1].stride as isize;
    }
    picture.allocator_data = Some(SendSyncNonNull::from_box(Box::new(allocation)).cast());
    Dav1dResult(0)
}

unsafe extern "C" fn release_picture(
    picture: *mut Dav1dPicture,
    _cookie: Option<SendSyncNonNull<c_void>>,
) {
    if let Some(allocation) = unsafe { (*picture).allocator_data } {
        drop(unsafe { allocation.cast::<Allocation>().into_box() });
    }
}
