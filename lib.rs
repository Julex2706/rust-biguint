use std::cmp::Ordering;
use std::fmt;
use std::iter::{Product, Sum};
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Deref, Div,
    DivAssign, Mul, MulAssign, Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub,
    SubAssign,
};
use std::str::FromStr;

/// A non-empty, normalized sequence of `u32` limbs, least-significant first.
///
/// Invariants, enforced by the constructors and by `edit`:
/// * there is always at least one limb;
/// * the most-significant limb is nonzero, unless it is the only limb (the value zero).
///
/// It dereferences to `&[u32]` for reading. There is deliberately no `DerefMut`,
/// since arbitrary mutation could break the invariants; use `edit` instead.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Limbs(Vec<u32>);

struct TrimOnDrop<'a>(&'a mut Vec<u32>);

impl Drop for TrimOnDrop<'_> {
    fn drop(&mut self) {
        Limbs::trim(self.0);
    }
}

impl Limbs {
    /// Builds from raw limbs, stripping high zero limbs and inserting a zero if empty.
    pub fn new(mut limbs: Vec<u32>) -> Self {
        Self::trim(&mut limbs);
        Self(limbs)
    }

    pub fn zero() -> Self {
        Self(vec![0])
    }

    /// The most-significant limb (never fails, because the sequence is non-empty).
    pub fn top(&self) -> u32 {
        self.0[self.0.len() - 1]
    }

    /// Mutates the underlying `Vec` freely, then restores the invariants.
    /// Panic safe.
    pub fn edit<R>(&mut self, f: impl FnOnce(&mut Vec<u32>) -> R) -> R {
        let mut guard = TrimOnDrop(&mut self.0);
        f(&mut guard.0)
    }

    pub fn into_vec(self) -> Vec<u32> {
        self.0
    }

    fn trim(limbs: &mut Vec<u32>) {
        while limbs.len() > 1 && limbs[limbs.len() - 1] == 0 {
            limbs.pop();
        }
        if limbs.is_empty() {
            limbs.push(0);
        }
    }
}

impl Deref for Limbs {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.0
    }
}

impl From<Vec<u32>> for Limbs {
    fn from(limbs: Vec<u32>) -> Self {
        Self::new(limbs)
    }
}

/// An arbitrary-precision, unsigned integer.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BigUint {
    limbs: Limbs,
}

// ---------------------------------------------------------------------------
// Limb-level helpers
// ---------------------------------------------------------------------------

/// Divides in place by a single limb, returning the remainder. Does not trim.
fn div_small_in_place(limbs: &mut [u32], divisor: u32) -> u32 {
    assert_ne!(divisor, 0, "division by zero");
    let mut rem = 0u64;
    for limb in limbs.iter_mut().rev() {
        let n = (rem << 32) | *limb as u64;
        *limb = (n / divisor as u64) as u32;
        rem = n % divisor as u64;
    }
    rem as u32
}

/// Shifts left by `s < 32` bits; with `extra`, the carry-out becomes a new top limb.
fn shl_small(x: &[u32], s: u32, extra: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(x.len() + 1);
    let mut carry = 0u32;
    for &limb in x {
        if s == 0 {
            out.push(limb);
        } else {
            out.push((limb << s) | carry);
            carry = limb >> (32 - s);
        }
    }
    if extra {
        out.push(carry);
    }
    out
}

/// Knuth's Algorithm D. Requires `v.len() >= 2`, `v` normalized, and `u >= v`.
fn knuth_div_rem(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    const B: u64 = 1 << 32;
    let n = v.len();
    let m = u.len() - n;
    let s = v[n - 1].leading_zeros();
    let v = shl_small(v, s, false);
    let mut u = shl_small(u, s, true);
    let mut q = vec![0u32; m + 1];
    let vh = v[n - 1] as u64;
    let vl = v[n - 2] as u64;

    for j in (0..=m).rev() {
        let num = ((u[j + n] as u64) << 32) | u[j + n - 1] as u64;
        let mut qhat = num / vh;
        let mut rhat = num % vh;
        while qhat >= B || qhat * vl > ((rhat << 32) | u[j + n - 2] as u64) {
            qhat -= 1;
            rhat += vh;
            if rhat >= B {
                break;
            }
        }

        // Multiply and subtract: u[j..=j+n] -= qhat * v.
        let mut borrow = 0i64;
        let mut carry = 0u64;
        for i in 0..n {
            let p = qhat * v[i] as u64 + carry;
            carry = p >> 32;
            let t = u[i + j] as i64 - borrow - (p & 0xFFFF_FFFF) as i64;
            u[i + j] = t as u32;
            borrow = (t < 0) as i64;
        }
        let t = u[j + n] as i64 - borrow - carry as i64;
        u[j + n] = t as u32;

        if t < 0 {
            // qhat was one too large: add v back.
            qhat -= 1;
            let mut c = 0u64;
            for i in 0..n {
                let sum = u[i + j] as u64 + v[i] as u64 + c;
                u[i + j] = sum as u32;
                c = sum >> 32;
            }
            u[j + n] = u[j + n].wrapping_add(c as u32);
        }
        q[j] = qhat as u32;
    }

    // The remainder is u[0..n] shifted back right by `s`.
    let mut r = Vec::with_capacity(n);
    for i in 0..n {
        r.push(if s == 0 { u[i] } else { (u[i] >> s) | (u[i + 1] << (32 - s)) });
    }
    (q, r)
}

fn zip_with(a: &[u32], b: &[u32], f: impl Fn(u32, u32) -> u32) -> Vec<u32> {
    let len = a.len().max(b.len());
    (0..len)
        .map(|i| f(a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0)))
        .collect()
}

// ---------------------------------------------------------------------------
// BigUint core
// ---------------------------------------------------------------------------

impl BigUint {
    pub fn zero() -> Self {
        Self { limbs: Limbs::zero() }
    }

    pub fn one() -> Self {
        Self::from_limbs(vec![1])
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 0
    }

    /// Number of significant bits (0 for zero).
    pub fn bits(&self) -> usize {
        let high = self.limbs.top();
        if high == 0 {
            return 0;
        }
        (self.limbs.len() - 1) * 32 + (32 - high.leading_zeros() as usize)
    }

    fn from_limbs(limbs: Vec<u32>) -> Self {
        Self { limbs: Limbs::new(limbs) }
    }

    fn cmp_ref(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        if self < rhs { None } else { Some(self - rhs) }
    }
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() { None } else { Some(self / rhs) }
    }
    pub fn checked_rem(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() { None } else { Some(self % rhs) }
    }
    pub fn saturating_sub(&self, rhs: &Self) -> Self {
        if self < rhs { Self::zero() } else { self - rhs }
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut result = Self::one();
        while exp != 0 {
            if exp & 1 == 1 {
                result *= &base;
            }
            exp >>= 1;
            if exp != 0 {
                base = &base * &base;
            }
        }
        result
    }

    /// Quotient and remainder. Panics if `divisor` is zero.
    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        assert!(!divisor.is_zero(), "division by zero");
        if self < divisor {
            return (Self::zero(), self.clone());
        }
        if divisor.limbs.len() == 1 {
            let (q, r) = self.div_small(divisor.limbs[0]);
            return (q, Self::from(r));
        }
        let (q, r) = knuth_div_rem(&self.limbs, &divisor.limbs);
        (Self::from_limbs(q), Self::from_limbs(r))
    }

    fn div_small(&self, divisor: u32) -> (Self, u32) {
        let mut limbs = self.limbs.to_vec();
        let rem = div_small_in_place(&mut limbs, divisor);
        (Self::from_limbs(limbs), rem)
    }

    /// `self = self * m + a`, in place.
    fn mul_small_add(&mut self, m: u32, a: u32) {
        self.limbs.edit(|v| {
            let mut carry = a as u64;
            for limb in v.iter_mut() {
                let n = *limb as u64 * m as u64 + carry;
                *limb = n as u32;
                carry = n >> 32;
            }
            if carry != 0 {
                v.push(carry as u32);
            }
        });
    }

    pub fn bit(&self, bit: usize) -> bool {
        self.limbs.get(bit / 32).is_some_and(|limb| limb & (1u32 << (bit % 32)) != 0)
    }

    pub fn set_bit(&mut self, bit: usize, value: bool) {
        let index = bit / 32;
        let mask = 1u32 << (bit % 32);
        if value {
            self.limbs.edit(|v| {
                if v.len() <= index {
                    v.resize(index + 1, 0);
                }
                v[index] |= mask;
            });
        } else if index < self.limbs.len() {
            self.limbs.edit(|v| v[index] &= !mask);
        }
    }

    /// `self & !rhs`. Unsigned bignums have no meaningful `!`, so this replaces it.
    pub fn and_not(&self, rhs: &Self) -> Self {
        Self::from_limbs(zip_with(&self.limbs, &rhs.limbs, |x, y| x & !y))
    }

    fn shl_bits(&self, amount: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let words = amount / 32;
        let bits = amount % 32;
        let capacity = words
            .checked_add(self.limbs.len())
            .and_then(|n| n.checked_add(1))
            .expect("BigUint shift is too large");
        let mut out = Vec::with_capacity(capacity);
        out.resize(words, 0);
        let mut carry = 0u64;
        for &limb in self.limbs.iter() {
            let value = ((limb as u64) << bits) | carry;
            out.push(value as u32);
            carry = value >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        Self::from_limbs(out)
    }

    fn shr_bits(&self, amount: usize) -> Self {
        let words = amount / 32;
        let bits = amount % 32;
        if words >= self.limbs.len() {
            return Self::zero();
        }
        let src = &self.limbs[words..];
        if bits == 0 {
            return Self::from_limbs(src.to_vec());
        }
        let mut out = vec![0u32; src.len()];
        let mut carry = 0u32;
        for i in (0..src.len()).rev() {
            out[i] = (src[i] >> bits) | carry;
            carry = src[i] << (32 - bits);
        }
        Self::from_limbs(out)
    }

    /// Digits in `radix` (2..=36), most-significant first, without any prefix.
    fn to_digits(&self, radix: u32, upper: bool) -> String {
        assert!((2..=36).contains(&radix), "radix must be in 2..=36");
        if self.is_zero() {
            return "0".to_string();
        }
        let alphabet: &[u8; 36] = if upper {
            b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        } else {
            b"0123456789abcdefghijklmnopqrstuvwxyz"
        };
        let mut out: Vec<u8> = Vec::new();
        if radix.is_power_of_two() {
            let shift = radix.trailing_zeros() as usize;
            for i in 0..self.bits().div_ceil(shift) {
                let digit = (0..shift).fold(0usize, |d, k| d | ((self.bit(i * shift + k) as usize) << k));
                out.push(alphabet[digit]);
            }
        } else {
            // Peel off the largest power of `radix` that fits in a limb at a time.
            let (mut chunk_digits, mut chunk) = (0u32, 1u64);
            while chunk * radix as u64 <= u32::MAX as u64 {
                chunk *= radix as u64;
                chunk_digits += 1;
            }
            let mut limbs = self.limbs.to_vec();
            while !limbs.is_empty() {
                let mut r = div_small_in_place(&mut limbs, chunk as u32);
                while limbs.last() == Some(&0) {
                    limbs.pop();
                }
                for _ in 0..chunk_digits {
                    out.push(alphabet[(r % radix) as usize]);
                    r /= radix;
                }
            }
        }
        while out.len() > 1 && out.last() == Some(&b'0') {
            out.pop();
        }
        out.reverse();
        String::from_utf8(out).expect("digits are ASCII")
    }
}

impl Default for BigUint {
    fn default() -> Self {
        Self::zero()
    }
}

// ---------------------------------------------------------------------------
// Formatting (all honor width, fill, alignment, `+`, `0` and `#` flags)
// ---------------------------------------------------------------------------

impl fmt::Debug for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigUint({self})")
    }
}
impl fmt::Display for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(true, "", &self.to_digits(10, false))
    }
}
impl fmt::Binary for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(true, "0b", &self.to_digits(2, false))
    }
}
impl fmt::Octal for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(true, "0o", &self.to_digits(8, false))
    }
}
impl fmt::LowerHex for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(true, "0x", &self.to_digits(16, false))
    }
}
impl fmt::UpperHex for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(true, "0x", &self.to_digits(16, true))
    }
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl Ord for BigUint {
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.cmp_ref(rhs)
    }
}

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

macro_rules! from_unsigned {
    ($($t:ty),* $(,)?) => {$ (
        impl From<$t> for BigUint {
            fn from(value: $t) -> Self {
                let mut n = value as u128;
                let mut limbs = Vec::new();
                loop {
                    limbs.push(n as u32);
                    n >>= 32;
                    if n == 0 { break; }
                }
                Self::from_limbs(limbs)
            }
        }
    )* };
}
from_unsigned!(u8, u16, u32, u64, u128, usize);

macro_rules! try_from_signed {
    ($($t:ty),* $(,)?) => {$ (
        impl TryFrom<$t> for BigUint {
            type Error = std::num::TryFromIntError;
            fn try_from(value: $t) -> Result<Self, Self::Error> {
                Ok(u128::try_from(value)?.into())
            }
        }
    )* };
}
try_from_signed!(i8, i16, i32, i64, i128, isize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TryFromBigUintError;
impl fmt::Display for TryFromBigUintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BigUint value is out of range for the target integer type")
    }
}
impl std::error::Error for TryFromBigUintError {}

macro_rules! try_into_primitive {
    ($($t:ty),* $(,)?) => {$ (
        impl TryFrom<&BigUint> for $t {
            type Error = TryFromBigUintError;
            fn try_from(value: &BigUint) -> Result<Self, Self::Error> {
                if value.limbs.len() > 4 { return Err(TryFromBigUintError); }
                let mut n = 0u128;
                for (i, &limb) in value.limbs.iter().enumerate() { n |= (limb as u128) << (i * 32); }
                <$t>::try_from(n).map_err(|_| TryFromBigUintError)
            }
        }
        impl TryFrom<BigUint> for $t {
            type Error = TryFromBigUintError;
            fn try_from(value: BigUint) -> Result<Self, Self::Error> { <$t>::try_from(&value) }
        }
    )* };
}
try_into_primitive!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseBigUintError;
impl fmt::Display for ParseBigUintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid unsigned integer")
    }
}
impl std::error::Error for ParseBigUintError {}

impl FromStr for BigUint {
    type Err = ParseBigUintError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.is_empty() {
            return Err(ParseBigUintError);
        }
        let mut result = Self::zero();
        // Nine decimal digits at a time (10^9 < 2^32).
        for chunk in s.as_bytes().chunks(9) {
            let mut value = 0u32;
            for &byte in chunk {
                if !byte.is_ascii_digit() {
                    return Err(ParseBigUintError);
                }
                value = value * 10 + (byte - b'0') as u32;
            }
            result.mul_small_add(10u32.pow(chunk.len() as u32), value);
        }
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// Operators (the macros below are shared by BigUint and BigInt)
// ---------------------------------------------------------------------------

impl<'a, 'b> Add<&'b BigUint> for &'a BigUint {
    type Output = BigUint;
    fn add(self, rhs: &'b BigUint) -> BigUint {
        let (long, short) = if self.limbs.len() >= rhs.limbs.len() {
            (&self.limbs, &rhs.limbs)
        } else {
            (&rhs.limbs, &self.limbs)
        };
        let mut out = Vec::with_capacity(long.len() + 1);
        let mut carry = 0u64;
        for (i, &a) in long.iter().enumerate() {
            let n = a as u64 + short.get(i).copied().unwrap_or(0) as u64 + carry;
            out.push(n as u32);
            carry = n >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        BigUint::from_limbs(out)
    }
}

impl<'a, 'b> Sub<&'b BigUint> for &'a BigUint {
    type Output = BigUint;
    fn sub(self, rhs: &'b BigUint) -> BigUint {
        assert!(self >= rhs, "BigUint subtraction underflow");
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = false;
        for (i, &a) in self.limbs.iter().enumerate() {
            let b = rhs.limbs.get(i).copied().unwrap_or(0);
            let (x, b1) = a.overflowing_sub(b);
            let (x, b2) = x.overflowing_sub(borrow as u32);
            out.push(x);
            borrow = b1 || b2;
        }
        BigUint::from_limbs(out)
    }
}

impl<'a, 'b> Mul<&'b BigUint> for &'a BigUint {
    type Output = BigUint;
    fn mul(self, rhs: &'b BigUint) -> BigUint {
        if self.is_zero() || rhs.is_zero() {
            return BigUint::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let n = a as u64 * b as u64 + out[i + j] as u64 + carry;
                out[i + j] = n as u32;
                carry = n >> 32;
            }
            out[i + rhs.limbs.len()] = carry as u32;
        }
        BigUint::from_limbs(out)
    }
}

impl<'a, 'b> Div<&'b BigUint> for &'a BigUint {
    type Output = BigUint;
    fn div(self, rhs: &'b BigUint) -> BigUint {
        self.div_rem(rhs).0
    }
}
impl<'a, 'b> Rem<&'b BigUint> for &'a BigUint {
    type Output = BigUint;
    fn rem(self, rhs: &'b BigUint) -> BigUint {
        self.div_rem(rhs).1
    }
}

macro_rules! bitwise_ref_op {
    ($trait:ident, $method:ident, $f:expr) => {
        impl<'a, 'b> $trait<&'b BigUint> for &'a BigUint {
            type Output = BigUint;
            fn $method(self, rhs: &'b BigUint) -> BigUint {
                BigUint::from_limbs(zip_with(&self.limbs, &rhs.limbs, $f))
            }
        }
    };
}
bitwise_ref_op!(BitAnd, bitand, |x, y| x & y);
bitwise_ref_op!(BitOr, bitor, |x, y| x | y);
bitwise_ref_op!(BitXor, bitxor, |x, y| x ^ y);

macro_rules! owned_and_borrowed_ops {
    ($big:ident, $trait:ident, $method:ident) => {
        impl $trait<$big> for $big { type Output = $big; fn $method(self, rhs: $big) -> $big { (&self).$method(&rhs) } }
        impl<'a> $trait<&'a $big> for $big { type Output = $big; fn $method(self, rhs: &'a $big) -> $big { (&self).$method(rhs) } }
        impl<'a> $trait<$big> for &'a $big { type Output = $big; fn $method(self, rhs: $big) -> $big { self.$method(&rhs) } }
    };
}
owned_and_borrowed_ops!(BigUint, Add, add);
owned_and_borrowed_ops!(BigUint, Sub, sub);
owned_and_borrowed_ops!(BigUint, Mul, mul);
owned_and_borrowed_ops!(BigUint, Div, div);
owned_and_borrowed_ops!(BigUint, Rem, rem);
owned_and_borrowed_ops!(BigUint, BitAnd, bitand);
owned_and_borrowed_ops!(BigUint, BitOr, bitor);
owned_and_borrowed_ops!(BigUint, BitXor, bitxor);

macro_rules! assign_ops {
    ($big:ident, $trait:ident, $method:ident, $op:tt) => {
        impl $trait<$big> for $big { fn $method(&mut self, rhs: $big) { *self = &*self $op &rhs; } }
        impl<'a> $trait<&'a $big> for $big { fn $method(&mut self, rhs: &'a $big) { *self = &*self $op rhs; } }
    };
}
assign_ops!(BigUint, AddAssign, add_assign, +);
assign_ops!(BigUint, SubAssign, sub_assign, -);
assign_ops!(BigUint, MulAssign, mul_assign, *);
assign_ops!(BigUint, DivAssign, div_assign, /);
assign_ops!(BigUint, RemAssign, rem_assign, %);
assign_ops!(BigUint, BitAndAssign, bitand_assign, &);
assign_ops!(BigUint, BitOrAssign, bitor_assign, |);
assign_ops!(BigUint, BitXorAssign, bitxor_assign, ^);

/// Shifts by any primitive integer amount (negative amounts panic).
macro_rules! shift_ops {
    ($big:ident; $($t:ty),* $(,)?) => {$ (
        impl Shl<$t> for $big {
            type Output = $big;
            fn shl(self, rhs: $t) -> $big { self.shl_bits(usize::try_from(rhs).expect("invalid shift amount")) }
        }
        impl Shl<$t> for &$big {
            type Output = $big;
            fn shl(self, rhs: $t) -> $big { self.shl_bits(usize::try_from(rhs).expect("invalid shift amount")) }
        }
        impl Shr<$t> for $big {
            type Output = $big;
            fn shr(self, rhs: $t) -> $big { self.shr_bits(usize::try_from(rhs).expect("invalid shift amount")) }
        }
        impl Shr<$t> for &$big {
            type Output = $big;
            fn shr(self, rhs: $t) -> $big { self.shr_bits(usize::try_from(rhs).expect("invalid shift amount")) }
        }
        impl ShlAssign<$t> for $big {
            fn shl_assign(&mut self, rhs: $t) { *self = self.shl_bits(usize::try_from(rhs).expect("invalid shift amount")); }
        }
        impl ShrAssign<$t> for $big {
            fn shr_assign(&mut self, rhs: $t) { *self = self.shr_bits(usize::try_from(rhs).expect("invalid shift amount")); }
        }
    )*};
}
shift_ops!(BigUint; u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

macro_rules! primitive_rhs_ops {
    ($big:ident; $($t:ty),* $(,)?) => {$ (
        impl Add<$t> for $big { type Output = $big; fn add(self, rhs: $t) -> $big { &self + &$big::from(rhs) } }
        impl Add<$t> for &$big { type Output = $big; fn add(self, rhs: $t) -> $big { self + &$big::from(rhs) } }
        impl Sub<$t> for $big { type Output = $big; fn sub(self, rhs: $t) -> $big { &self - &$big::from(rhs) } }
        impl Sub<$t> for &$big { type Output = $big; fn sub(self, rhs: $t) -> $big { self - &$big::from(rhs) } }
        impl Mul<$t> for $big { type Output = $big; fn mul(self, rhs: $t) -> $big { &self * &$big::from(rhs) } }
        impl Mul<$t> for &$big { type Output = $big; fn mul(self, rhs: $t) -> $big { self * &$big::from(rhs) } }
        impl Div<$t> for $big { type Output = $big; fn div(self, rhs: $t) -> $big { &self / &$big::from(rhs) } }
        impl Div<$t> for &$big { type Output = $big; fn div(self, rhs: $t) -> $big { self / &$big::from(rhs) } }
        impl Rem<$t> for $big { type Output = $big; fn rem(self, rhs: $t) -> $big { &self % &$big::from(rhs) } }
        impl Rem<$t> for &$big { type Output = $big; fn rem(self, rhs: $t) -> $big { self % &$big::from(rhs) } }
        impl BitAnd<$t> for $big { type Output = $big; fn bitand(self, rhs: $t) -> $big { &self & &$big::from(rhs) } }
        impl BitAnd<$t> for &$big { type Output = $big; fn bitand(self, rhs: $t) -> $big { self & &$big::from(rhs) } }
        impl BitOr<$t> for $big { type Output = $big; fn bitor(self, rhs: $t) -> $big { &self | &$big::from(rhs) } }
        impl BitOr<$t> for &$big { type Output = $big; fn bitor(self, rhs: $t) -> $big { self | &$big::from(rhs) } }
        impl BitXor<$t> for $big { type Output = $big; fn bitxor(self, rhs: $t) -> $big { &self ^ &$big::from(rhs) } }
        impl BitXor<$t> for &$big { type Output = $big; fn bitxor(self, rhs: $t) -> $big { self ^ &$big::from(rhs) } }
        impl AddAssign<$t> for $big { fn add_assign(&mut self, rhs: $t) { *self += $big::from(rhs); } }
        impl SubAssign<$t> for $big { fn sub_assign(&mut self, rhs: $t) { *self -= $big::from(rhs); } }
        impl MulAssign<$t> for $big { fn mul_assign(&mut self, rhs: $t) { *self *= $big::from(rhs); } }
        impl DivAssign<$t> for $big { fn div_assign(&mut self, rhs: $t) { *self /= $big::from(rhs); } }
        impl RemAssign<$t> for $big { fn rem_assign(&mut self, rhs: $t) { *self %= $big::from(rhs); } }
        impl BitAndAssign<$t> for $big { fn bitand_assign(&mut self, rhs: $t) { *self &= $big::from(rhs); } }
        impl BitOrAssign<$t> for $big { fn bitor_assign(&mut self, rhs: $t) { *self |= $big::from(rhs); } }
        impl BitXorAssign<$t> for $big { fn bitxor_assign(&mut self, rhs: $t) { *self ^= $big::from(rhs); } }
    )* };
}
primitive_rhs_ops!(BigUint; u8, u16, u32, u64, u128, usize);

macro_rules! primitive_lhs_ops {
    ($big:ident; $($t:ty),* $(,)?) => {$ (
        impl Add<$big> for $t { type Output = $big; fn add(self, rhs: $big) -> $big { $big::from(self) + rhs } }
        impl Add<&$big> for $t { type Output = $big; fn add(self, rhs: &$big) -> $big { $big::from(self) + rhs } }
        impl Mul<$big> for $t { type Output = $big; fn mul(self, rhs: $big) -> $big { $big::from(self) * rhs } }
        impl Mul<&$big> for $t { type Output = $big; fn mul(self, rhs: &$big) -> $big { $big::from(self) * rhs } }
        impl Sub<$big> for $t { type Output = $big; fn sub(self, rhs: $big) -> $big { $big::from(self) - rhs } }
        impl Sub<&$big> for $t { type Output = $big; fn sub(self, rhs: &$big) -> $big { $big::from(self) - rhs } }
        impl Div<$big> for $t { type Output = $big; fn div(self, rhs: $big) -> $big { $big::from(self) / rhs } }
        impl Div<&$big> for $t { type Output = $big; fn div(self, rhs: &$big) -> $big { $big::from(self) / rhs } }
        impl Rem<$big> for $t { type Output = $big; fn rem(self, rhs: $big) -> $big { $big::from(self) % rhs } }
        impl Rem<&$big> for $t { type Output = $big; fn rem(self, rhs: &$big) -> $big { $big::from(self) % rhs } }
        impl BitAnd<$big> for $t { type Output = $big; fn bitand(self, rhs: $big) -> $big { $big::from(self) & rhs } }
        impl BitAnd<&$big> for $t { type Output = $big; fn bitand(self, rhs: &$big) -> $big { $big::from(self) & rhs } }
        impl BitOr<$big> for $t { type Output = $big; fn bitor(self, rhs: $big) -> $big { $big::from(self) | rhs } }
        impl BitOr<&$big> for $t { type Output = $big; fn bitor(self, rhs: &$big) -> $big { $big::from(self) | rhs } }
        impl BitXor<$big> for $t { type Output = $big; fn bitxor(self, rhs: $big) -> $big { $big::from(self) ^ rhs } }
        impl BitXor<&$big> for $t { type Output = $big; fn bitxor(self, rhs: &$big) -> $big { $big::from(self) ^ rhs } }
    )* };
}
primitive_lhs_ops!(BigUint; u8, u16, u32, u64, u128, usize);

impl Sum for BigUint {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}
impl<'a> Sum<&'a BigUint> for BigUint {
    fn sum<I: Iterator<Item = &'a BigUint>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}
impl Product for BigUint {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}
impl<'a> Product<&'a BigUint> for BigUint {
    fn product<I: Iterator<Item = &'a BigUint>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}

// ===========================================================================
// BigInt
// ===========================================================================

/// An arbitrary-precision, signed integer (sign + magnitude).
///
/// Invariant: zero is never negative, so the derived `Eq` and `Hash` are correct.
///
/// Semantics, matching Rust's primitive integers where they exist:
/// * `/` truncates toward zero and `%` takes the sign of the dividend
///   (`div_euclid` / `rem_euclid` are provided too);
/// * `&`, `|`, `^`, `!` and `bit`/`set_bit` use infinite two's-complement semantics,
///   and `>>` is arithmetic (rounds toward negative infinity);
/// * `bits()` is the bit length of the magnitude;
/// * formatting prints the sign followed by the magnitude (`-0x2a`, not two's complement).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BigInt {
    negative: bool,
    magnitude: BigUint,
}

/// Two's-complement negation of a fixed-width limb vector, in place.
fn negate_in_place(limbs: &mut [u32]) {
    let mut carry = true;
    for limb in limbs.iter_mut() {
        let (x, c) = (!*limb).overflowing_add(carry as u32);
        *limb = x;
        carry = c;
    }
}

fn signed_add(an: bool, am: &BigUint, bn: bool, bm: &BigUint) -> BigInt {
    if an == bn {
        BigInt::from_sign_magnitude(an, am + bm)
    } else {
        match am.cmp(bm) {
            Ordering::Equal => BigInt::zero(),
            Ordering::Greater => BigInt::from_sign_magnitude(an, am - bm),
            Ordering::Less => BigInt::from_sign_magnitude(bn, bm - am),
        }
    }
}

impl BigInt {
    pub fn zero() -> Self {
        Self { negative: false, magnitude: BigUint::zero() }
    }

    pub fn one() -> Self {
        Self::from(BigUint::one())
    }

    /// Builds a value from a sign and a magnitude; a zero magnitude is never negative.
    pub fn from_sign_magnitude(negative: bool, magnitude: BigUint) -> Self {
        Self { negative: negative && !magnitude.is_zero(), magnitude }
    }

    pub fn magnitude(&self) -> &BigUint {
        &self.magnitude
    }

    pub fn unsigned_abs(&self) -> BigUint {
        self.magnitude.clone()
    }

    pub fn abs(&self) -> Self {
        Self::from(self.magnitude.clone())
    }

    pub fn is_zero(&self) -> bool {
        self.magnitude.is_zero()
    }

    pub fn is_negative(&self) -> bool {
        self.negative
    }

    pub fn is_positive(&self) -> bool {
        !self.negative && !self.is_zero()
    }

    /// `-1`, `0` or `1`.
    pub fn signum(&self) -> Self {
        if self.is_zero() { Self::zero() } else { Self::from_sign_magnitude(self.negative, BigUint::one()) }
    }

    /// Number of significant bits of the magnitude (0 for zero).
    pub fn bits(&self) -> usize {
        self.magnitude.bits()
    }

    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() { None } else { Some(self / rhs) }
    }
    pub fn checked_rem(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() { None } else { Some(self % rhs) }
    }

    pub fn pow(&self, exp: u32) -> Self {
        Self::from_sign_magnitude(self.negative && exp % 2 == 1, self.magnitude.pow(exp))
    }

    /// Truncating quotient and remainder (remainder has the dividend's sign).
    /// Panics if `divisor` is zero.
    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        let (q, r) = self.magnitude.div_rem(&divisor.magnitude);
        (
            Self::from_sign_magnitude(self.negative != divisor.negative, q),
            Self::from_sign_magnitude(self.negative, r),
        )
    }

    pub fn div_euclid(&self, divisor: &Self) -> Self {
        let (q, r) = self.div_rem(divisor);
        if r.negative {
            if divisor.negative { q + 1u8 } else { q - 1u8 }
        } else {
            q
        }
    }

    /// Always non-negative.
    pub fn rem_euclid(&self, divisor: &Self) -> Self {
        let r = self % divisor;
        if r.negative { r + divisor.abs() } else { r }
    }

    /// Bit `bit` of the infinite two's-complement representation.
    pub fn bit(&self, bit: usize) -> bool {
        if self.negative {
            !(&self.magnitude - &BigUint::one()).bit(bit)
        } else {
            self.magnitude.bit(bit)
        }
    }

    /// Sets bit `bit` of the infinite two's-complement representation.
    pub fn set_bit(&mut self, bit: usize, value: bool) {
        if self.bit(bit) != value {
            *self ^= BigInt::one() << bit;
        }
    }

    /// `self & !rhs`.
    pub fn and_not(&self, rhs: &Self) -> Self {
        self & !rhs
    }

    fn shl_bits(&self, amount: usize) -> Self {
        Self::from_sign_magnitude(self.negative, self.magnitude.shl_bits(amount))
    }

    /// Arithmetic shift: floor(self / 2^amount).
    fn shr_bits(&self, amount: usize) -> Self {
        if !self.negative {
            Self::from_sign_magnitude(false, self.magnitude.shr_bits(amount))
        } else {
            // floor(-m / 2^n) = -(((m - 1) >> n) + 1)
            let shifted = (&self.magnitude - &BigUint::one()).shr_bits(amount);
            Self::from_sign_magnitude(true, &shifted + &BigUint::one())
        }
    }

    /// Two's complement in exactly `len` limbs (`len` must leave room for the sign bit).
    fn to_twos(&self, len: usize) -> Vec<u32> {
        let mut limbs = self.magnitude.limbs.to_vec();
        limbs.resize(len, 0);
        if self.negative {
            negate_in_place(&mut limbs);
        }
        limbs
    }

    fn from_twos(mut limbs: Vec<u32>) -> Self {
        let negative = limbs.last().is_some_and(|&top| top >> 31 == 1);
        if negative {
            negate_in_place(&mut limbs);
        }
        Self::from_sign_magnitude(negative, BigUint::from_limbs(limbs))
    }

    fn bitwise(&self, rhs: &Self, f: impl Fn(u32, u32) -> u32) -> Self {
        let len = self.magnitude.limbs.len().max(rhs.magnitude.limbs.len()) + 1;
        let (a, b) = (self.to_twos(len), rhs.to_twos(len));
        Self::from_twos(a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect())
    }
}

impl Default for BigInt {
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigInt({self})")
    }
}
impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(!self.negative, "", &self.magnitude.to_digits(10, false))
    }
}
impl fmt::Binary for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(!self.negative, "0b", &self.magnitude.to_digits(2, false))
    }
}
impl fmt::Octal for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(!self.negative, "0o", &self.magnitude.to_digits(8, false))
    }
}
impl fmt::LowerHex for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(!self.negative, "0x", &self.magnitude.to_digits(16, false))
    }
}
impl fmt::UpperHex for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(!self.negative, "0x", &self.magnitude.to_digits(16, true))
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl Ord for BigInt {
    fn cmp(&self, rhs: &Self) -> Ordering {
        match (self.negative, rhs.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => self.magnitude.cmp(&rhs.magnitude),
            (true, true) => rhs.magnitude.cmp(&self.magnitude),
        }
    }
}

// ---------------------------------------------------------------------------
// BigInt conversions (including to and from BigUint)
// ---------------------------------------------------------------------------

impl From<BigUint> for BigInt {
    fn from(magnitude: BigUint) -> Self {
        Self { negative: false, magnitude }
    }
}
impl From<&BigUint> for BigInt {
    fn from(magnitude: &BigUint) -> Self {
        Self::from(magnitude.clone())
    }
}

macro_rules! bigint_from_unsigned {
    ($($t:ty),* $(,)?) => {$ (
        impl From<$t> for BigInt {
            fn from(value: $t) -> Self { Self::from(BigUint::from(value)) }
        }
    )* };
}
bigint_from_unsigned!(u8, u16, u32, u64, u128, usize);

macro_rules! bigint_from_signed {
    ($($t:ty),* $(,)?) => {$ (
        impl From<$t> for BigInt {
            fn from(value: $t) -> Self {
                let value = value as i128;
                Self::from_sign_magnitude(value < 0, BigUint::from(value.unsigned_abs()))
            }
        }
    )* };
}
bigint_from_signed!(i8, i16, i32, i64, i128, isize);

/// Returned when a `BigInt` does not fit the target type (including negative to `BigUint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TryFromBigIntError;
impl fmt::Display for TryFromBigIntError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BigInt value is out of range for the target type")
    }
}
impl std::error::Error for TryFromBigIntError {}

impl TryFrom<&BigInt> for BigUint {
    type Error = TryFromBigIntError;
    fn try_from(value: &BigInt) -> Result<Self, Self::Error> {
        if value.negative { Err(TryFromBigIntError) } else { Ok(value.magnitude.clone()) }
    }
}
impl TryFrom<BigInt> for BigUint {
    type Error = TryFromBigIntError;
    fn try_from(value: BigInt) -> Result<Self, Self::Error> {
        if value.negative { Err(TryFromBigIntError) } else { Ok(value.magnitude) }
    }
}

macro_rules! bigint_try_into_primitive {
    ($($t:ty),* $(,)?) => {$ (
        impl TryFrom<&BigInt> for $t {
            type Error = TryFromBigIntError;
            fn try_from(value: &BigInt) -> Result<Self, Self::Error> {
                let m = u128::try_from(&value.magnitude).map_err(|_| TryFromBigIntError)?;
                if value.negative {
                    if m > 1u128 << 127 { return Err(TryFromBigIntError); }
                    <$t>::try_from((m as i128).wrapping_neg()).map_err(|_| TryFromBigIntError)
                } else {
                    <$t>::try_from(m).map_err(|_| TryFromBigIntError)
                }
            }
        }
        impl TryFrom<BigInt> for $t {
            type Error = TryFromBigIntError;
            fn try_from(value: BigInt) -> Result<Self, Self::Error> { <$t>::try_from(&value) }
        }
    )* };
}
bigint_try_into_primitive!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseBigIntError;
impl fmt::Display for ParseBigIntError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid integer")
    }
}
impl std::error::Error for ParseBigIntError {}

impl FromStr for BigInt {
    type Err = ParseBigIntError;
    /// Accepts an optional leading `+` or `-` followed by at least one decimal digit.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (negative, digits) = match s.as_bytes().first() {
            Some(b'-') => (true, &s[1..]),
            Some(b'+') => (false, &s[1..]),
            _ => (false, s),
        };
        let magnitude = digits.parse::<BigUint>().map_err(|_| ParseBigIntError)?;
        Ok(Self::from_sign_magnitude(negative, magnitude))
    }
}

// ---------------------------------------------------------------------------
// BigInt operators
// ---------------------------------------------------------------------------

impl Neg for BigInt {
    type Output = BigInt;
    fn neg(self) -> BigInt {
        BigInt::from_sign_magnitude(!self.negative, self.magnitude)
    }
}
impl Neg for &BigInt {
    type Output = BigInt;
    fn neg(self) -> BigInt {
        BigInt::from_sign_magnitude(!self.negative, self.magnitude.clone())
    }
}

/// `!x == -x - 1`.
impl Not for &BigInt {
    type Output = BigInt;
    fn not(self) -> BigInt {
        -(self + 1u8)
    }
}
impl Not for BigInt {
    type Output = BigInt;
    fn not(self) -> BigInt {
        !&self
    }
}

impl<'a, 'b> Add<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn add(self, rhs: &'b BigInt) -> BigInt {
        signed_add(self.negative, &self.magnitude, rhs.negative, &rhs.magnitude)
    }
}
impl<'a, 'b> Sub<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn sub(self, rhs: &'b BigInt) -> BigInt {
        signed_add(self.negative, &self.magnitude, !rhs.negative, &rhs.magnitude)
    }
}
impl<'a, 'b> Mul<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn mul(self, rhs: &'b BigInt) -> BigInt {
        BigInt::from_sign_magnitude(self.negative != rhs.negative, &self.magnitude * &rhs.magnitude)
    }
}
impl<'a, 'b> Div<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn div(self, rhs: &'b BigInt) -> BigInt {
        self.div_rem(rhs).0
    }
}
impl<'a, 'b> Rem<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn rem(self, rhs: &'b BigInt) -> BigInt {
        self.div_rem(rhs).1
    }
}
impl<'a, 'b> BitAnd<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn bitand(self, rhs: &'b BigInt) -> BigInt {
        self.bitwise(rhs, |x, y| x & y)
    }
}
impl<'a, 'b> BitOr<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn bitor(self, rhs: &'b BigInt) -> BigInt {
        self.bitwise(rhs, |x, y| x | y)
    }
}
impl<'a, 'b> BitXor<&'b BigInt> for &'a BigInt {
    type Output = BigInt;
    fn bitxor(self, rhs: &'b BigInt) -> BigInt {
        self.bitwise(rhs, |x, y| x ^ y)
    }
}

owned_and_borrowed_ops!(BigInt, Add, add);
owned_and_borrowed_ops!(BigInt, Sub, sub);
owned_and_borrowed_ops!(BigInt, Mul, mul);
owned_and_borrowed_ops!(BigInt, Div, div);
owned_and_borrowed_ops!(BigInt, Rem, rem);
owned_and_borrowed_ops!(BigInt, BitAnd, bitand);
owned_and_borrowed_ops!(BigInt, BitOr, bitor);
owned_and_borrowed_ops!(BigInt, BitXor, bitxor);
assign_ops!(BigInt, AddAssign, add_assign, +);
assign_ops!(BigInt, SubAssign, sub_assign, -);
assign_ops!(BigInt, MulAssign, mul_assign, *);
assign_ops!(BigInt, DivAssign, div_assign, /);
assign_ops!(BigInt, RemAssign, rem_assign, %);
assign_ops!(BigInt, BitAndAssign, bitand_assign, &);
assign_ops!(BigInt, BitOrAssign, bitor_assign, |);
assign_ops!(BigInt, BitXorAssign, bitxor_assign, ^);
shift_ops!(BigInt; u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);
primitive_rhs_ops!(BigInt; u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);
primitive_lhs_ops!(BigInt; u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

impl Sum for BigInt {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}
impl<'a> Sum<&'a BigInt> for BigInt {
    fn sum<I: Iterator<Item = &'a BigInt>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}
impl Product for BigInt {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}
impl<'a> Product<&'a BigInt> for BigInt {
    fn product<I: Iterator<Item = &'a BigInt>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        // Biased toward 0 and u32::MAX limbs to hit Knuth D's rare branches.
        fn big(&mut self, max_limbs: u64) -> BigUint {
            let len = 1 + self.next() % max_limbs;
            BigUint::from_limbs(
                (0..len)
                    .map(|_| match self.next() % 5 {
                        0 => 0,
                        1 => u32::MAX,
                        _ => (self.next() >> 16) as u32,
                    })
                    .collect(),
            )
        }
    }

    #[test]
    fn limbs_invariants() {
        assert_eq!(&*Limbs::new(vec![]), &[0]);
        assert_eq!(&*Limbs::new(vec![0, 0, 0]), &[0]);
        assert_eq!(&*Limbs::new(vec![5, 0, 7, 0, 0]), &[5, 0, 7]);
        let mut l = Limbs::new(vec![1, 2]);
        l.edit(|v| v[1] = 0);
        assert_eq!(&*l, &[1]);
        l.edit(|v| v.clear());
        assert_eq!(&*l, &[0]);
        assert_eq!(Limbs::new(vec![1, 2, 3]).iter().sum::<u32>(), 6); // slice methods via Deref
        assert_eq!(Limbs::new(vec![1, 2, 3]).top(), 3);
    }

    #[test]
    fn arithmetic() {
        let a = BigUint::from(u64::MAX);
        let b = BigUint::from(1u8);
        assert_eq!((&a + &b).to_string(), "18446744073709551616");
        assert_eq!((&a * &a).to_string(), "340282366920938463426481119284349108225");
        let (q, r) = (&a * &a).div_rem(&a);
        assert_eq!(q, a);
        assert_eq!(r, BigUint::zero());
        assert_eq!((&BigUint::from(1000u32) / &BigUint::from(37u8)).to_string(), "27");
        assert_eq!((&BigUint::from(1000u32) % &BigUint::from(37u8)).to_string(), "1");
        assert_eq!(BigUint::zero().pow(0), BigUint::one());
        assert_eq!(BigUint::from(2u8).pow(100).to_string(), "1267650600228229401496703205376");
    }

    #[test]
    fn matches_u128() {
        let mut r = Rng(88172645463325252);
        for _ in 0..20_000 {
            let a = ((r.next() as u128) << (r.next() % 64)) | r.next() as u128;
            let b = ((r.next() as u128) >> (r.next() % 64)) | 1;
            let (x, y) = (BigUint::from(a), BigUint::from(b));
            assert_eq!(&x + &y, BigUint::from(a.wrapping_add(b)));
            if a >= b {
                assert_eq!(&x - &y, BigUint::from(a - b));
            }
            assert_eq!(&x / &y, BigUint::from(a / b));
            assert_eq!(&x % &y, BigUint::from(a % b));
            assert_eq!(&x & &y, BigUint::from(a & b));
            assert_eq!(&x | &y, BigUint::from(a | b));
            assert_eq!(&x ^ &y, BigUint::from(a ^ b));
            assert_eq!(x.and_not(&y), BigUint::from(a & !b));
            assert_eq!(x.cmp(&y), a.cmp(&b));
            assert_eq!(x.bits(), 128 - a.leading_zeros() as usize);
            assert_eq!(x.to_string(), a.to_string());
            assert_eq!(format!("{x:x}"), format!("{a:x}"));
            assert_eq!(format!("{x:o}"), format!("{a:o}"));
            assert_eq!(format!("{x:b}"), format!("{a:b}"));
            let s = (r.next() % 128) as usize;
            assert_eq!(&x >> s, BigUint::from(a >> s));
        }
    }

    #[test]
    fn division_identities() {
        let mut r = Rng(1234567);
        for _ in 0..3000 {
            let a = r.big(40);
            let mut b = r.big(30);
            if b.is_zero() {
                b = BigUint::one();
            }
            let (q, rem) = a.div_rem(&b);
            assert!(rem < b);
            assert_eq!(&(&q * &b) + &rem, a);
            assert_eq!(a.to_string().parse::<BigUint>().unwrap(), a);
            assert_eq!(&(&a << 77usize) >> 77usize, a);
        }
    }

    #[test]
    fn bitwise_and_shifts() {
        let n = BigUint::from(0x1234_5678_9abc_def0u64);
        assert_eq!((&n >> 32usize).to_string(), 0x1234_5678u32.to_string());
        assert_eq!((&n << 32usize).to_string(), "5634002667681019488601374720");
        assert_eq!((&n & &BigUint::from(0xffffu32)).to_string(), "57072");
        assert_eq!(&n ^ &n, BigUint::zero());
        // and_not keeps the high bits of the left side, which `!` could not.
        let big = BigUint::from(1u8) << 100usize;
        assert_eq!(big.and_not(&BigUint::from(1u8)), big);
        assert_eq!(big.and_not(&big), BigUint::zero());
        let mut m = BigUint::zero();
        m.set_bit(70, true);
        assert!(m.bit(70) && m.bits() == 71);
        m.set_bit(70, false);
        assert!(m.is_zero());
        m.set_bit(500, false); // clearing out of range is a no-op
        assert!(m.is_zero());
    }

    #[test]
    fn conversions() {
        let n: BigUint = "12345678901234567890".parse().unwrap();
        assert_eq!(n.to_string(), "12345678901234567890");
        assert_eq!(format!("{n:x}"), "ab54a98ceb1f0ad2");
        assert_eq!(u64::try_from(&n).unwrap(), 12_345_678_901_234_567_890);
        assert!(u32::try_from(&n).is_err());
        assert!(BigUint::try_from(-1i32).is_err());
        assert!("".parse::<BigUint>().is_err());
        assert!("12a".parse::<BigUint>().is_err());
        assert_eq!("000000000000000000000".parse::<BigUint>().unwrap(), BigUint::zero());
    }

    #[test]
    fn formatting_flags() {
        let n = BigUint::from(42u8);
        assert_eq!(format!("[{n:>8}] [{n:08}] [{n:<6}] [{n:+}]"), "[      42] [00000042] [42    ] [+42]");
        assert_eq!(format!("{n:#010x} {n:#b} {n:#o} {n:#X}"), "0x0000002a 0b101010 0o52 0x2A");
        assert_eq!(format!("{:05}", BigUint::zero()), "00000");
        assert_eq!(format!("{n:?}"), "BigUint(42)");
    }

    // ----- BigInt -----

    /// Random i128 with at most `bits` significant bits (bits <= 120), random sign.
    fn small(r: &mut Rng, bits: u32) -> i128 {
        let v = ((((r.next() as u128) << 64) | r.next() as u128) >> (128 - bits)) as i128;
        if r.next() & 1 == 1 { -v } else { v }
    }

    fn big_int(r: &mut Rng, max_limbs: u64) -> BigInt {
        BigInt::from_sign_magnitude(r.next() & 1 == 1, r.big(max_limbs))
    }

    #[test]
    fn bigint_matches_i128() {
        let mut r = Rng(0x9E3779B97F4A7C15);
        for _ in 0..20_000 {
            let (ba, bb) = (1 + (r.next() % 100) as u32, 1 + (r.next() % 100) as u32);
            let a = small(&mut r, ba);
            let mut b = small(&mut r, bb);
            if b == 0 {
                b = 1;
            }
            let (x, y) = (BigInt::from(a), BigInt::from(b));
            assert_eq!(&x + &y, BigInt::from(a + b));
            assert_eq!(&x - &y, BigInt::from(a - b));
            assert_eq!(&x / &y, BigInt::from(a / b));
            assert_eq!(&x % &y, BigInt::from(a % b));
            assert_eq!(x.div_euclid(&y), BigInt::from(a.div_euclid(b)));
            assert_eq!(x.rem_euclid(&y), BigInt::from(a.rem_euclid(b)));
            assert_eq!(&x & &y, BigInt::from(a & b));
            assert_eq!(&x | &y, BigInt::from(a | b));
            assert_eq!(&x ^ &y, BigInt::from(a ^ b));
            assert_eq!(x.and_not(&y), BigInt::from(a & !b));
            assert_eq!(!&x, BigInt::from(!a));
            assert_eq!(-&x, BigInt::from(-a));
            assert_eq!(x.cmp(&y), a.cmp(&b));
            assert_eq!(x.bits(), 128 - a.unsigned_abs().leading_zeros() as usize);
            assert_eq!(x.to_string(), a.to_string());
            let sign = if a < 0 { "-" } else { "" };
            assert_eq!(format!("{x:x}"), format!("{sign}{:x}", a.unsigned_abs()));
            assert_eq!(format!("{x:b}"), format!("{sign}{:b}", a.unsigned_abs()));
            assert_eq!(x.to_string().parse::<BigInt>().unwrap(), x);
            assert_eq!(i128::try_from(&x).unwrap(), a);
            assert_eq!(x.signum(), BigInt::from(a.signum()));

            let (m, n) = (small(&mut r, 60), small(&mut r, 60));
            assert_eq!(BigInt::from(m) * BigInt::from(n), BigInt::from(m * n));
            let s = (r.next() % 60) as usize;
            assert_eq!(BigInt::from(m) << s, BigInt::from(m << s));
            let s = (r.next() % 128) as usize;
            assert_eq!(&x >> s, BigInt::from(a >> s));

            let bit = (r.next() % 127) as usize;
            assert_eq!(x.bit(bit), (a >> bit) & 1 == 1);
            let mut z = x.clone();
            z.set_bit(bit, true);
            assert_eq!(z, BigInt::from(a | (1i128 << bit)));
            z.set_bit(bit, false);
            assert_eq!(z, BigInt::from(a & !(1i128 << bit)));

            let base = small(&mut r, 20);
            let exp = (r.next() % 6) as u32;
            assert_eq!(BigInt::from(base).pow(exp), BigInt::from(base.pow(exp)));
        }
    }

    #[test]
    fn bigint_identities() {
        let mut r = Rng(42424242);
        for _ in 0..2000 {
            let (a, c) = (big_int(&mut r, 30), big_int(&mut r, 30));
            let mut b = big_int(&mut r, 20);
            if b.is_zero() {
                b = BigInt::one();
            }
            let (q, rem) = a.div_rem(&b);
            assert_eq!(&(&q * &b) + &rem, a);
            assert!(rem.magnitude() < b.magnitude());
            assert!(rem.is_zero() || rem.is_negative() == a.is_negative());
            let e = a.rem_euclid(&b);
            assert!(!e.is_negative() && e.magnitude() < b.magnitude());
            assert_eq!(&(&a.div_euclid(&b) * &b) + &e, a);
            assert_eq!(&(&a + &b) - &b, a);
            assert_eq!(&a * &(&b + &c), &(&a * &b) + &(&a * &c));
            assert_eq!(&(&a << 77usize) >> 77usize, a);
            assert_eq!(!!&a, a);
            assert_eq!(&(&a & &b) + &(&a | &b), &a + &b);
            assert_eq!(&a ^ &b, &(&a | &b) - &(&a & &b));
            assert_eq!(a.and_not(&b), &a & &!&b);
            // arithmetic shift is floor division by a power of two
            let k = 1 + (r.next() % 70) as usize;
            assert_eq!(&a >> k, a.div_euclid(&(BigInt::one() << k)));
            assert_eq!(a.to_string().parse::<BigInt>().unwrap(), a);
        }
    }

    #[test]
    fn bigint_zero_is_never_negative() {
        assert!(!(-BigInt::zero()).is_negative());
        assert_eq!(-BigInt::zero(), BigInt::zero());
        assert!(!(BigInt::from(-5i32) + 5u8).is_negative());
        assert!(!(BigInt::from(-5i32) * 0u8).is_negative());
        assert!(!(BigInt::from(-1i32) >> 5usize).is_zero()); // floor(-1/32) = -1
        assert_eq!(BigInt::from(-1i32) >> 5usize, BigInt::from(-1i32));
        assert!(!BigInt::from_sign_magnitude(true, BigUint::zero()).is_negative());
        assert!(!"-0".parse::<BigInt>().unwrap().is_negative());
        assert_eq!(BigInt::from(-7i32).signum(), BigInt::from(-1i32));
        assert_eq!(BigInt::from(-7i32).pow(3), BigInt::from(-343i32));
        assert_eq!(BigInt::from(-7i32).pow(0), BigInt::one());
    }

    #[test]
    fn bigint_conversions() {
        let min = BigInt::from(i128::MIN);
        assert_eq!(i128::try_from(&min).unwrap(), i128::MIN);
        assert!(i64::try_from(&min).is_err());
        assert!(i128::try_from(&(&min - 1u8)).is_err());
        let umax = BigInt::from(u128::MAX);
        assert_eq!(u128::try_from(&umax).unwrap(), u128::MAX);
        assert!(i128::try_from(&umax).is_err());
        assert!(u8::try_from(BigInt::from(-1i32)).is_err());
        assert_eq!(i8::try_from(BigInt::from(-128i32)).unwrap(), -128);
        assert!(i8::try_from(BigInt::from(-129i32)).is_err());
        assert_eq!(u64::try_from(BigInt::from(u64::MAX)).unwrap(), u64::MAX);

        // BigUint <-> BigInt
        let u: BigUint = "123456789012345678901234567890123456789012345".parse().unwrap();
        let i = BigInt::from(&u);
        assert_eq!(i.to_string(), u.to_string());
        assert_eq!(BigUint::try_from(&i).unwrap(), u);
        assert_eq!(BigUint::try_from(i.clone()).unwrap(), u);
        assert_eq!(BigUint::try_from(-i.clone()), Err(TryFromBigIntError));
        assert_eq!((-i).magnitude(), &u);
        assert_eq!(BigUint::try_from(BigInt::zero()).unwrap(), BigUint::zero());

        // parsing
        assert_eq!("+7".parse::<BigInt>().unwrap(), BigInt::from(7u8));
        assert_eq!("-007".parse::<BigInt>().unwrap(), BigInt::from(-7i32));
        for bad in ["", "-", "+", "--1", "1-", "1 ", "0x10"] {
            assert!(bad.parse::<BigInt>().is_err(), "{bad:?}");
        }
        // unsuffixed literals work for BigInt
        let x = BigInt::from(10u8);
        assert_eq!(&x + 1, BigInt::from(11u8));
        assert_eq!(&x - 20, BigInt::from(-10i32));
        assert_eq!(-3 * &x, BigInt::from(-30i32));
    }

    #[test]
    fn bigint_formatting_flags() {
        let n = BigInt::from(-42i32);
        assert_eq!(format!("[{n:>8}] [{n:08}] [{n:<6}] [{n:+}]"), "[     -42] [-0000042] [-42   ] [-42]");
        assert_eq!(format!("{n:#x} {n:#b} {n:#o} {n:#X}"), "-0x2a -0b101010 -0o52 -0x2A");
        assert_eq!(format!("{:+}", BigInt::from(42u8)), "+42");
        assert_eq!(format!("{n:?}"), "BigInt(-42)");
    }
}
