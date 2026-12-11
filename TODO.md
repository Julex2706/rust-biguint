TODO

* [ ]	Make Limbs::edit panic-safe using an RAII guard that calls Limbs::trim in Drop.
    * Restore the non-empty, normalized-limbs invariant even if the edit closure panics.
    * Avoid cloning or allocating.


```rust
struct TrimOnDrop<'a>(&'a mut Vec<u32>);

impl Drop for TrimOnDrop<'_> {
    fn drop(&mut self) {
        Limbs::trim(self.0);
    }
}

impl Limbs {
    pub fn edit<R>(&mut self, f: impl FnOnce(&mut Vec<u32>) -> R) -> R {
        let mut guard = TrimOnDrop(&mut self.0);
        f(&mut guard.0)
    }
}
```
