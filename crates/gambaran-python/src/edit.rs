//! Python argument parsing and wrappers for image editing operations.

use gambaran::{
    edit::{
        ChannelSelector, Colour, EditError, LutInput, Samples, from_samples, join, merge, new_image,
    },
    filter,
};
use pyo3::{
    IntoPyObjectExt,
    buffer::PyBuffer,
    exceptions::{PyIndexError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyList, PyTuple},
};

use crate::{Image, profile::Profile, thread_count};

fn invalid(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn edit_error(error: EditError) -> PyErr {
    match error {
        EditError::Invalid(message) => PyValueError::new_err(message),
        EditError::Type(message) => PyTypeError::new_err(message),
        EditError::Index(message) => PyIndexError::new_err(message),
        EditError::Decode(error) => crate::error(error),
    }
}

fn samples_of(object: &Bound<'_, PyAny>) -> PyResult<(Samples, Vec<usize>)> {
    let py = object.py();
    if let Ok(buffer) = PyBuffer::<u8>::get(object) {
        return Ok((Samples::U8(buffer.to_vec(py)?), buffer.shape().to_vec()));
    }
    if let Ok(buffer) = PyBuffer::<u16>::get(object) {
        return Ok((Samples::U16(buffer.to_vec(py)?), buffer.shape().to_vec()));
    }
    if let Ok(buffer) = PyBuffer::<i16>::get(object) {
        return Ok((Samples::I16(buffer.to_vec(py)?), buffer.shape().to_vec()));
    }
    if let Ok(buffer) = PyBuffer::<u32>::get(object) {
        return Ok((Samples::U32(buffer.to_vec(py)?), buffer.shape().to_vec()));
    }
    if let Ok(buffer) = PyBuffer::<i32>::get(object) {
        return Ok((Samples::I32(buffer.to_vec(py)?), buffer.shape().to_vec()));
    }
    if let Ok(buffer) = PyBuffer::<f32>::get(object) {
        return Ok((Samples::F32(buffer.to_vec(py)?), buffer.shape().to_vec()));
    }
    Err(PyTypeError::new_err(
        "expected an array of uint8, uint16, int16, uint32, int32 or float32",
    ))
}

fn colour_of(value: &Bound<'_, PyAny>) -> PyResult<Colour> {
    match value.extract::<f32>() {
        Ok(one) => Ok(Colour::One(one)),
        Err(_) => Ok(Colour::Values(value.extract()?)),
    }
}

fn profile_arg(profile: Option<&Bound<'_, PyAny>>) -> PyResult<Option<gambaran::profile::Profile>> {
    profile
        .map(Profile::of)
        .transpose()
        .map(|profile| profile.map(|profile| profile.inner))
}

#[pyfunction]
#[pyo3(signature = (array, mode = None, *, bit_depth = None, palette = None, profile = None, threads = -1))]
fn from_array(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    mode: Option<&str>,
    bit_depth: Option<u8>,
    palette: Option<&Bound<'_, PyAny>>,
    profile: Option<&Bound<'_, PyAny>>,
    threads: i64,
) -> PyResult<Image> {
    let threads = thread_count(threads)?;
    let (samples, shape) = samples_of(array)?;
    let palette = palette.map(samples_of).transpose()?;
    let profile = profile_arg(profile)?;
    py.detach(|| from_samples(samples, shape, mode, bit_depth, palette, profile, threads))
        .map(Image::from_core)
        .map_err(edit_error)
}

#[pyfunction(name = "new")]
#[pyo3(signature = (mode, size, color = None, *, bit_depth = 8, profile = None, threads = -1))]
fn new_image_py(
    py: Python<'_>,
    mode: &str,
    size: (u32, u32),
    color: Option<&Bound<'_, PyAny>>,
    bit_depth: u8,
    profile: Option<&Bound<'_, PyAny>>,
    threads: i64,
) -> PyResult<Image> {
    let threads = thread_count(threads)?;
    let color = color.map(colour_of).transpose()?;
    let profile = profile_arg(profile)?;
    py.detach(|| new_image(mode, size, color, bit_depth, profile, threads))
        .map(Image::from_core)
        .map_err(edit_error)
}

#[pyfunction(name = "merge")]
fn merge_py(py: Python<'_>, images: Vec<PyRef<'_, Image>>, mode: &str) -> PyResult<Image> {
    let refs: Vec<&gambaran::Image> = images.iter().map(|image| image.core()).collect();
    py.detach(|| merge(&refs, mode))
        .map(Image::from_core)
        .map_err(edit_error)
}

#[pyfunction(name = "join")]
#[pyo3(signature = (images, direction = "horizontal", *, background = None))]
fn join_py(
    py: Python<'_>,
    images: Vec<PyRef<'_, Image>>,
    direction: &str,
    background: Option<&Bound<'_, PyAny>>,
) -> PyResult<Image> {
    let refs: Vec<&gambaran::Image> = images.iter().map(|image| image.core()).collect();
    let background = background.map(colour_of).transpose()?;
    py.detach(|| join(&refs, direction, background))
        .map(Image::from_core)
        .map_err(edit_error)
}

/// The colours a `palette` argument names, and how many channels they have.
fn palette_colours(palette: &Bound<'_, PyAny>) -> PyResult<(Vec<filter::Colour>, usize)> {
    let bad =
        || invalid("a palette has 1 to 256 colours of 3 or 4 values, or gray levels, all 8-bit");
    let colours: Vec<Vec<u8>> = if let Ok(image) = palette.cast::<Image>() {
        let (_, _, table) = image.get().core().plane_handles().map_err(crate::error)?;
        let table = table
            .filter(|table| {
                image.get().core().layout().space == gambaran::convert::Space::Palette
                    && table.bit_depth == 8
            })
            .ok_or_else(bad)?;
        table
            .data
            .chunks_exact(table.width as usize)
            .map(<[u8]>::to_vec)
            .collect()
    } else if let Ok((Samples::U8(values), shape)) = samples_of(palette) {
        match shape.as_slice() {
            [_] => values.iter().map(|&v| vec![v; 3]).collect(),
            [_, wide] if *wide > 0 => values.chunks_exact(*wide).map(<[u8]>::to_vec).collect(),
            _ => return Err(bad()),
        }
    } else if let Ok(grays) = palette.extract::<Vec<u8>>() {
        grays.into_iter().map(|v| vec![v; 3]).collect()
    } else {
        palette.extract().map_err(|_| bad())?
    };
    let channels = colours.first().map_or(0, Vec::len);
    if !(1..=256).contains(&colours.len())
        || !matches!(channels, 3 | 4)
        || colours.iter().any(|colour| colour.len() != channels)
    {
        return Err(bad());
    }
    let colours = colours
        .iter()
        .map(|c| std::array::from_fn(|n| c.get(n).copied().unwrap_or(0)))
        .collect();
    Ok((colours, channels))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(from_array, module)?)?;
    module.add_function(wrap_pyfunction!(new_image_py, module)?)?;
    module.add_function(wrap_pyfunction!(merge_py, module)?)?;
    module.add_function(wrap_pyfunction!(join_py, module)?)?;
    Ok(())
}

#[pymethods]
impl Image {
    fn with_planes(&self, planes: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let planes = planes
            .iter()
            .map(samples_of)
            .collect::<PyResult<Vec<_>>>()?;
        self.core()
            .with_planes(planes)
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn with_palette(&self, palette: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (samples, shape) = samples_of(palette)?;
        self.core()
            .with_palette((samples, shape))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (r#box))]
    fn crop(&self, py: Python<'_>, r#box: (i64, i64, i64, i64)) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.crop(r#box))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn rot(&self, py: Python<'_>, angle: i64) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.rot(angle))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn flip(&self, py: Python<'_>, direction: &str) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.flip(direction))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn lut(&self, py: Python<'_>, table: &Bound<'_, PyAny>) -> PyResult<Self> {
        let table = if table.is_instance_of::<PyList>() || table.is_instance_of::<PyTuple>() {
            LutInput::List(table.extract()?)
        } else {
            let (samples, shape) = samples_of(table)?;
            LutInput::Array(samples, shape)
        };
        let core = self.core();
        py.detach(|| core.lut(table))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn histogram(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let core = self.core();
        py.detach(|| core.histogram()).map_err(edit_error)
    }

    fn extrema(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let core = self.core();
        let (sample, found) = py.detach(|| core.extrema()).map_err(edit_error)?;
        let pairs = found
            .into_iter()
            .map(|(low, high)| match sample {
                gambaran::core::pixel::SampleType::Float => (low, high).into_py_any(py),
                gambaran::core::pixel::SampleType::Signed => {
                    (low as i64, high as i64).into_py_any(py)
                }
                gambaran::core::pixel::SampleType::Integer => {
                    (low as u64, high as u64).into_py_any(py)
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        match &pairs[..] {
            [one] => Ok(one.clone_ref(py)),
            _ => PyTuple::new(py, pairs)?.into_py_any(py),
        }
    }

    #[pyo3(signature = (size = 3))]
    fn median(&self, py: Python<'_>, size: usize) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.median(size))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (kernel, scale = None, offset = 0.0, edge = "clamp"))]
    fn filter(
        &self,
        py: Python<'_>,
        kernel: Vec<Vec<f32>>,
        scale: Option<f32>,
        offset: f32,
        edge: &str,
    ) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.filter(kernel, scale, offset, edge))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (radius, method = "gaussian"))]
    fn blur(&self, py: Python<'_>, radius: f32, method: &str) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.blur(radius, method))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (size = 3))]
    fn min_filter(&self, py: Python<'_>, size: usize) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.min_filter(size))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (size = 3))]
    fn max_filter(&self, py: Python<'_>, size: usize) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.max_filter(size))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (palette = None, *, colors = None, dither = Some("floyd-steinberg")))]
    fn quantize(
        &self,
        py: Python<'_>,
        palette: Option<&Bound<'_, PyAny>>,
        colors: Option<usize>,
        dither: Option<&str>,
    ) -> PyResult<Self> {
        if palette.is_some() && colors.is_some() {
            return Err(invalid("give a palette or a number of colors, not both"));
        }
        let palette = palette.map(palette_colours).transpose()?;
        let core = self.core();
        py.detach(|| core.quantize(palette, colors, dither))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn channel(&self, py: Python<'_>, channel: &Bound<'_, PyAny>) -> PyResult<Self> {
        let selector = match channel.extract::<String>() {
            Ok(name) => ChannelSelector::Name(name),
            Err(_) => ChannelSelector::Index(channel.extract()?),
        };
        let core = self.core();
        py.detach(|| core.channel(selector))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (background = None))]
    fn flatten(&self, py: Python<'_>, background: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let background = background.map(colour_of).transpose()?;
        let core = self.core();
        py.detach(|| core.flatten(background))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    fn drop_alpha(&self, py: Python<'_>) -> PyResult<Self> {
        let core = self.core();
        py.detach(|| core.drop_alpha())
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (other, position = (0, 0), *, mask = None))]
    fn paste(
        &self,
        py: Python<'_>,
        other: &Image,
        position: (i64, i64),
        mask: Option<&Image>,
    ) -> PyResult<Self> {
        let core = self.core();
        let other = other.core();
        let mask = mask.map(Image::core);
        py.detach(|| core.paste(other, position, mask))
            .map(Self::from_core)
            .map_err(edit_error)
    }

    #[pyo3(signature = (x, y, width, height, *, extend = None, background = None))]
    #[allow(clippy::too_many_arguments)]
    fn embed(
        &self,
        py: Python<'_>,
        x: i64,
        y: i64,
        width: u32,
        height: u32,
        extend: Option<&str>,
        background: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let background = background.map(colour_of).transpose()?;
        let core = self.core();
        py.detach(|| core.embed(x, y, width, height, extend, background))
            .map(Self::from_core)
            .map_err(edit_error)
    }
}
