//! Shared headless processing engine for CLI and GUI frontends.

pub mod estimate;
pub mod export;
pub mod ffmpeg;
mod gif;
pub mod leftovers;
mod ordered;
pub mod pipeline;
pub mod sequence;
pub mod shared;
pub mod video;
mod webp;

pub mod options;
mod projected;
pub mod mesh;
pub mod timeline;
pub mod timing;
pub mod batch;
pub mod benchmark;
#[cfg(feature = "ml")]
pub mod downloads;
/// A build without ML has nothing to get.
#[cfg(not(feature = "ml"))]
pub mod downloads {
    pub enum Download {}

    impl Download {
        pub fn start(_superpoint: bool) -> Option<std::sync::Arc<Self>> {
            None
        }
        pub fn size(_superpoint: bool) -> u64 {
            0
        }
        pub fn progress(&self) -> (u64, u64) {
            match *self {}
        }
        pub fn result(&self) -> Option<&Result<(), String>> {
            match *self {}
        }
        pub fn cancelled(&self) -> bool {
            match *self {}
        }
        pub fn cancel(&self) {
            match *self {}
        }
    }

    pub fn allowed() -> bool {
        false
    }
}
