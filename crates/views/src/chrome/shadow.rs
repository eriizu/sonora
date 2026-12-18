use std::fs::File;
use std::io::Write as _;
use std::mem::ManuallyDrop;
use std::os::fd::AsFd as _;

use anyhow::{Context as _, Result, bail};
use gpui::{Decorations, Pixels, Tiling, Window};
use raw_window_handle::{
    HasDisplayHandle as _, HasWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use wayland_backend::client::{Backend, ObjectId};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_buffer::WlBuffer,
    wl_compositor::WlCompositor,
    wl_region::WlRegion,
    wl_registry,
    wl_shm::{self, WlShm},
    wl_shm_pool::WlShmPool,
    wl_subcompositor::WlSubcompositor,
    wl_subsurface::WlSubsurface,
    wl_surface::WlSurface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy as _, QueueHandle, delegate_noop};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};

/// One blurred layer of a shadow, in the terms CSS gives a `box-shadow`.
struct Layer {
    blur: f32,
    spread: f32,
    alpha: f32,
}

/// The shadow libadwaita draws around the focused window.
const FOCUSED: &[Layer] = &[
    Layer {
        blur: 14.,
        spread: 5.,
        alpha: 0.15,
    },
    Layer {
        blur: 5.,
        spread: 2.,
        alpha: 0.1,
    },
    Layer {
        blur: 0.,
        spread: 1.,
        alpha: 0.05,
    },
];
/// The shadow libadwaita draws around every other window.
const BACKDROP: &[Layer] = &[
    Layer {
        blur: 10.,
        spread: 5.,
        alpha: 0.08,
    },
    Layer {
        blur: 0.,
        spread: 1.,
        alpha: 0.05,
    },
];
/// How far the shadow reaches out of the window, the widest layer's blur and spread.
const MARGIN: i32 = 20;
/// The straight middle of the drawn shadow. The edges stretch its centre pixel, whose
/// neighbours are the same, so scaling it blends nothing else in.
const MIDDLE: i32 = 3;
/// How far the shadow runs under the window's edge, so no gap shows through its smoothed corners.
const TUCK: f32 = 1.;

/// Everything the shadow's look depends on. A change to any of it redraws or moves the shadow.
#[derive(Clone, Copy, PartialEq)]
struct Look {
    width: i32,
    height: i32,
    radius: f32,
    active: bool,
}

/// The shadow around a Wayland window that draws its own frame, since a compositor such as
/// GNOME's gives those none. It lives on surfaces of its own below the window's, so the window
/// keeps its size and its layout knows nothing of it.
#[derive(Default)]
pub(crate) struct WindowShadow {
    surfaces: Surfaces,
    look: Option<Look>,
}

#[derive(Default)]
enum Surfaces {
    #[default]
    Unmade,
    /// Dropping these talks to the display, which may already be gone while the app quits, so
    /// only `WindowShadow::release` does it.
    Made(ManuallyDrop<Frame>),
    /// The window is not a Wayland one, or the compositor lacks what the shadow needs.
    Unavailable,
}

impl WindowShadow {
    /// Brings the shadow in step with the window. Called while the window renders, so the
    /// change lands with the frame being drawn.
    pub(crate) fn update(&mut self, radius: Option<Pixels>, window: &Window) {
        let look = framed(window).then(|| {
            let zoom = window.zoom();
            let size = window.viewport_size();
            Look {
                width: (f32::from(size.width) * zoom).round() as i32,
                height: (f32::from(size.height) * zoom).round() as i32,
                radius: f32::from(radius.unwrap_or_default()) * zoom,
                active: window.is_window_active(),
            }
        });
        if look == self.look {
            return;
        }
        if matches!(self.surfaces, Surfaces::Unmade) {
            self.surfaces = match Frame::new(window) {
                Ok(Some(frame)) => Surfaces::Made(ManuallyDrop::new(frame)),
                Ok(None) => Surfaces::Unavailable,
                Err(error) => {
                    log::warn!("shadow: cannot draw the window shadow: {error:#}");
                    Surfaces::Unavailable
                }
            };
        }
        let Surfaces::Made(frame) = &mut self.surfaces else {
            return;
        };
        self.look = look;
        if let Err(error) = frame.show(look) {
            log::warn!("shadow: cannot update the window shadow: {error:#}");
        }
    }

    /// Takes the shadow down. Only to be called while the app still runs, since the display
    /// connection it uses is GPUI's.
    pub(crate) fn release(&mut self) {
        if let Surfaces::Made(frame) = std::mem::take(&mut self.surfaces) {
            ManuallyDrop::into_inner(frame).destroy();
        }
    }
}

/// Whether the window floats free with a frame of its own. One that is maximized, fullscreen
/// or tiled would cast its shadow over its neighbours.
fn framed(window: &Window) -> bool {
    let Decorations::Client { tiling } = window.window_decorations() else {
        return false;
    };
    tiling == Tiling::default() && !window.is_maximized() && !window.is_fullscreen()
}

/// One of the eight surfaces around the window, named by its column and row in a grid of three.
struct Tile {
    column: usize,
    row: usize,
    surface: WlSurface,
    subsurface: WlSubsurface,
    viewport: WpViewport,
}

/// The shadow's surfaces. Four corners keep their size and four edges stretch between them, so
/// resizing the window moves them without drawing anything again.
struct Frame {
    tiles: Vec<Tile>,
    /// The drawn shadow with the radius and focus it was drawn for.
    buffer: Option<(f32, bool, WlBuffer)>,
    shm: WlShm,
    queue: EventQueue<Events>,
}

impl Frame {
    /// Hangs empty surfaces below the window's, or answers `None` for a window that is not a
    /// Wayland one.
    fn new(window: &Window) -> Result<Option<Self>> {
        let RawWindowHandle::Wayland(handle) = HasWindowHandle::window_handle(window)?.as_raw()
        else {
            return Ok(None);
        };
        let RawDisplayHandle::Wayland(display) = window.display_handle()?.as_raw() else {
            return Ok(None);
        };
        // SAFETY: the display outlives the frame, which is leaked unless it is released while
        // the app, and with it GPUI's connection, is alive.
        let backend = unsafe { Backend::from_foreign_display(display.display.as_ptr().cast()) };
        let connection = Connection::from_backend(backend);
        // SAFETY: the surface belongs to `window`, and `parent` does not outlive this call.
        let parent =
            unsafe { ObjectId::from_ptr(WlSurface::interface(), handle.surface.as_ptr().cast()) }
                .context("cannot read the window's surface")?;
        let parent = WlSurface::from_id(&connection, parent)?;

        let (globals, queue) = registry_queue_init::<Events>(&connection)?;
        let events = queue.handle();
        let compositor: WlCompositor = globals.bind(&events, 4..=4, ())?;
        let subcompositor: WlSubcompositor = globals.bind(&events, 1..=1, ())?;
        let viewporter: WpViewporter = globals.bind(&events, 1..=1, ())?;
        let shm: WlShm = globals.bind(&events, 1..=1, ())?;

        // Pointer input falls through the shadow to whatever is behind it.
        let untouchable = compositor.create_region(&events, ());
        let tiles = (0..9)
            .filter(|cell| *cell != 4)
            .map(|cell| {
                let surface = compositor.create_surface(&events, ());
                surface.set_input_region(Some(&untouchable));
                let subsurface = subcompositor.get_subsurface(&surface, &parent, &events, ());
                subsurface.place_below(&parent);
                let viewport = viewporter.get_viewport(&surface, &events, ());
                Tile {
                    column: cell % 3,
                    row: cell / 3,
                    surface,
                    subsurface,
                    viewport,
                }
            })
            .collect();
        untouchable.destroy();
        viewporter.destroy();
        subcompositor.destroy();

        Ok(Some(Self {
            tiles,
            buffer: None,
            shm,
            queue,
        }))
    }

    /// Lays the surfaces around a window of that look, or hides them. It shows with the
    /// window's next commit, which every one of these surfaces waits for.
    fn show(&mut self, look: Option<Look>) -> Result<()> {
        self.queue.dispatch_pending(&mut Events)?;
        let look = look.filter(|look| {
            let corners = 2 * reach(look.radius);
            look.width > corners && look.height > corners
        });
        let Some(look) = look else {
            for tile in &self.tiles {
                tile.surface.attach(None, 0, 0);
                tile.surface.commit();
            }
            return Ok(());
        };

        let kept = self
            .buffer
            .take_if(|(radius, active, _)| *radius == look.radius && *active == look.active);
        let stale = self.buffer.take();
        let (_, _, buffer) = self.buffer.insert(match kept {
            Some(kept) => kept,
            None => (look.radius, look.active, self.draw(look)?),
        });
        for tile in &self.tiles {
            let x = Span::new(tile.column, look.width, look.radius);
            let y = Span::new(tile.row, look.height, look.radius);
            tile.subsurface.set_position(x.position, y.position);
            tile.viewport.set_source(
                f64::from(x.source),
                f64::from(y.source),
                f64::from(x.taken),
                f64::from(y.taken),
            );
            tile.viewport.set_destination(x.length, y.length);
            tile.surface.attach(Some(buffer), 0, 0);
            tile.surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
            tile.surface.commit();
        }
        if let Some((_, _, stale)) = stale {
            stale.destroy();
        }
        Ok(())
    }

    /// Draws the shadow into memory shared with the compositor.
    fn draw(&self, look: Look) -> Result<WlBuffer> {
        let layers = match look.active {
            true => FOCUSED,
            false => BACKDROP,
        };
        let side = side(look.radius);
        let pixels: Vec<u8> = shade(look.radius, layers)
            .into_iter()
            .flat_map(|alpha| (((alpha * 255.).round() as u32) << 24).to_ne_bytes())
            .collect();
        let memory = rustix::fs::memfd_create("sonora-shadow", rustix::fs::MemfdFlags::CLOEXEC)
            .context("cannot allocate the shadow")?;
        let mut memory = File::from(memory);
        memory
            .write_all(&pixels)
            .context("cannot write the shadow")?;
        let Ok(length) = i32::try_from(pixels.len()) else {
            bail!("cannot share a shadow of {} bytes", pixels.len());
        };
        let events = self.queue.handle();
        let pool = self.shm.create_pool(memory.as_fd(), length, &events, ());
        let format = wl_shm::Format::Argb8888;
        let buffer = pool.create_buffer(0, side, side, side * 4, format, &events, ());
        pool.destroy();
        Ok(buffer)
    }

    fn destroy(self) {
        for tile in self.tiles {
            tile.viewport.destroy();
            tile.subsurface.destroy();
            tile.surface.destroy();
        }
        if let Some((_, _, buffer)) = self.buffer {
            buffer.destroy();
        }
    }
}

/// Where a tile stands along one axis of the window, and the part of the drawing it shows.
struct Span {
    position: i32,
    length: i32,
    source: i32,
    taken: i32,
}

impl Span {
    /// `cell` is 0 at the window's start, 1 between its corners and 2 at its end.
    fn new(cell: usize, window: i32, radius: f32) -> Self {
        let reach = reach(radius);
        let corner = MARGIN + reach;
        match cell {
            0 => Self {
                position: -MARGIN,
                length: corner,
                source: 0,
                taken: corner,
            },
            1 => Self {
                position: reach,
                length: window - 2 * reach,
                source: corner + MIDDLE / 2,
                taken: 1,
            },
            _ => Self {
                position: window - reach,
                length: corner,
                source: corner + MIDDLE,
                taken: corner,
            },
        }
    }
}

/// How far along an edge a corner of that radius still bends the shadow.
fn reach(radius: f32) -> i32 {
    radius.ceil() as i32 + MARGIN
}

/// The side of the square the shadow is drawn in.
fn side(radius: f32) -> i32 {
    2 * (MARGIN + reach(radius)) + MIDDLE
}

/// The opacity of every pixel of the shadow around the smallest window with corners of that
/// radius, left clear under the window itself so a see-through one is not darkened.
fn shade(radius: f32, layers: &[Layer]) -> Vec<f32> {
    let side = side(radius) as usize;
    let half = side as f32 / 2.;
    let window = half - MARGIN as f32;
    let distances = |half_window: f32, radius: f32| {
        (0..side * side).map(move |pixel| {
            let x = (pixel % side) as f32 + 0.5 - half;
            let y = (pixel / side) as f32 + 0.5 - half;
            distance(x, y, half_window, radius)
        })
    };

    let mut light = vec![1.; side * side];
    for layer in layers {
        let radius = match radius > 0. {
            true => radius + layer.spread,
            false => 0.,
        };
        let shape = distances(window + layer.spread, radius)
            .map(|distance| (0.5 - distance).clamp(0., 1.))
            .collect();
        let blurred = blur(shape, side, layer.blur);
        for (light, shade) in light.iter_mut().zip(blurred) {
            *light *= 1. - shade * layer.alpha;
        }
    }
    light
        .into_iter()
        .zip(distances(window, radius))
        .map(|(light, distance)| (1. - light) * (distance + TUCK + 0.5).clamp(0., 1.))
        .collect()
}

/// How far a point lies outside a rounded square centred on the origin, negative inside it.
fn distance(x: f32, y: f32, half: f32, radius: f32) -> f32 {
    let x = x.abs() - half + radius;
    let y = y.abs() - half + radius;
    x.max(0.).hypot(y.max(0.)) + x.max(y).min(0.) - radius
}

/// Blurs a square image the way CSS does, with a Gaussian whose deviation is half of `radius`
/// and which ends at `radius`.
fn blur(image: Vec<f32>, side: usize, radius: f32) -> Vec<f32> {
    if radius <= 0. {
        return image;
    }
    let reach = radius.ceil() as isize;
    let deviation = radius / 2.;
    let kernel: Vec<f32> = (-reach..=reach)
        .map(|step| (-0.5 * (step as f32 / deviation).powi(2)).exp())
        .collect();
    let total: f32 = kernel.iter().sum();
    // Each pass blurs the rows and turns the image on its side, so two passes do both axes.
    let pass = |image: Vec<f32>| -> Vec<f32> {
        (0..side * side)
            .map(|pixel| {
                let (row, column) = (pixel % side, pixel / side);
                let sum: f32 = kernel
                    .iter()
                    .zip(-reach..)
                    .filter_map(|(weight, step)| {
                        let column = column.checked_add_signed(step)?;
                        (column < side).then(|| image[row * side + column] * weight)
                    })
                    .sum();
                sum / total
            })
            .collect()
    };
    pass(pass(image))
}

/// Receives the events of the shadow's surfaces, none of which matter to it.
struct Events;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for Events {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(Events: WlCompositor);
delegate_noop!(Events: WlSubcompositor);
delegate_noop!(Events: WlSubsurface);
delegate_noop!(Events: WlRegion);
delegate_noop!(Events: WlShmPool);
delegate_noop!(Events: WpViewporter);
delegate_noop!(Events: WpViewport);
delegate_noop!(Events: ignore WlShm);
delegate_noop!(Events: ignore WlBuffer);
delegate_noop!(Events: ignore WlSurface);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_drawing_can_be_cut_into_stretching_edges() {
        for radius in [0., 10., 17.5] {
            let side = side(radius) as usize;
            let shade = shade(radius, FOCUSED);
            let at = |x: usize, y: usize| shade[y * side + x];
            let middle = side / 2;
            for depth in 0..side {
                let centre = at(middle, depth);
                assert!((at(middle - 1, depth) - centre).abs() < 1e-3);
                assert!((at(middle + 1, depth) - centre).abs() < 1e-3);
            }
            // Gone by the rim, dark at the window's edge and clear under the window.
            assert!(at(middle, 0) < 1. / 255.);
            assert!(at(middle, MARGIN as usize - 1) > 0.1);
            assert_eq!(at(middle, MARGIN as usize + 3), 0.);
        }
    }

    #[test]
    fn the_tiles_meet_around_the_window() {
        let spans = [0, 1, 2].map(|cell| Span::new(cell, 900, 10.));
        assert_eq!(spans[0].position, -MARGIN);
        assert_eq!(spans[0].position + spans[0].length, spans[1].position);
        assert_eq!(spans[1].position + spans[1].length, spans[2].position);
        assert_eq!(spans[2].position + spans[2].length, 900 + MARGIN);
        assert_eq!(spans[2].source + spans[2].taken, side(10.));
    }
}
