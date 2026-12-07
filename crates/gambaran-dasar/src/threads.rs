//! How many threads the caller allows one decode.
//!
//! A decoder reads this where it is created, on the thread that asked for the
//! pixels. It is scoped rather than passed down because stills, animations and
//! grid tiles all create their decoders in different places.

use std::{cell::Cell, num::NonZeroUsize};

thread_local! {
    static REQUESTED: Cell<Option<NonZeroUsize>> = const { Cell::new(None) };
}

/// The most any decoder here accepts, which is dav1d's limit.
pub const MAX: usize = 256;

/// Runs `work` allowing it `threads`, or each decoder's own default for `None`.
pub fn with<T>(threads: Option<NonZeroUsize>, work: impl FnOnce() -> T) -> T {
    // Restored on drop, so a decoder that panics does not leave its count behind.
    struct Restore(Option<NonZeroUsize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            REQUESTED.set(self.0);
        }
    }
    let _restore = Restore(REQUESTED.replace(threads));
    work()
}

/// The count asked for, if one was.
#[must_use]
pub fn requested() -> Option<usize> {
    REQUESTED.get().map(NonZeroUsize::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_lasts_only_as_long_as_the_work() {
        assert_eq!(requested(), None);
        with(NonZeroUsize::new(3), || {
            assert_eq!(requested(), Some(3));
            with(None, || assert_eq!(requested(), None));
            assert_eq!(requested(), Some(3));
        });
        assert_eq!(requested(), None);
    }
}
