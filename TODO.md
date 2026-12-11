TODO

* [ ]	Make Limbs::edit panic-safe using an RAII guard that calls Limbs::trim in Drop.
    * Restore the non-empty, normalized-limbs invariant even if the edit closure panics.
    * Avoid cloning or allocating.
