// The Linux font backend reaches this API through `dirs-sys`. These are our own adapters to
// `Option`, written from the docs.rs 0.2.0 signatures so we don't ship the MPL implementation.
#![no_std]

pub trait OptionExt<T> {
    fn contains<U: PartialEq<T>>(&self, x: &U) -> bool;
    fn map_or2<U, F: FnOnce(T) -> U>(self, f: F, default: U) -> U;
    fn map_or_else2<U, F: FnOnce(T) -> U, D: FnOnce() -> U>(self, f: F, default: D) -> U;
}

impl<T> OptionExt<T> for Option<T> {
    fn contains<U: PartialEq<T>>(&self, x: &U) -> bool {
        self.as_ref().is_some_and(|value| x == value)
    }

    fn map_or2<U, F: FnOnce(T) -> U>(self, f: F, default: U) -> U {
        self.map_or(default, f)
    }

    fn map_or_else2<U, F: FnOnce(T) -> U, D: FnOnce() -> U>(self, f: F, default: D) -> U {
        self.map_or_else(default, f)
    }
}
