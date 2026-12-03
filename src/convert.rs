//! Float conversions that match torch's CPU casts bit for bit.

use half::f16;

use crate::dtype::OutDtype;

/// Round one float32 to bfloat16 the way torch's CPU cast does: to nearest, ties to even.
/// A NaN becomes `0xffff`, which is what that cast writes for one.
#[inline]
pub const fn f32_to_bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0xffff;
    }
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// bfloat16, as the 16 bits an archive or a torch tensor holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    #[inline]
    pub fn from_f32(value: f32) -> Bf16 {
        Bf16(f32_to_bf16_bits(value))
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

/// IEEE binary16, as the 16 bits an archive or a torch tensor holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct F16(pub u16);

impl F16 {
    #[inline]
    pub fn from_f32(value: f32) -> F16 {
        F16(f16::from_f32(value).to_bits())
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        f16::from_bits(self.0).to_f32()
    }
}

/// One kind of decoded element. `from_f32` rounds exactly as torch's cast from
/// float32 to that dtype does, so converting a curve's levels before gathering them
/// gives the same tensor as gathering first and converting after.
pub trait Element: Copy + Send + Sync {
    const DTYPE: OutDtype;
    fn from_f32(value: f32) -> Self;
    fn from_f64(value: f64) -> Self;
    fn to_f32(self) -> f32;
    fn to_f64(self) -> f64;
}

impl Element for f32 {
    const DTYPE: OutDtype = OutDtype::Float32;

    #[inline]
    fn from_f32(value: f32) -> f32 {
        value
    }

    #[inline]
    fn from_f64(value: f64) -> f32 {
        value as f32
    }

    #[inline]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Element for f64 {
    const DTYPE: OutDtype = OutDtype::Float64;

    #[inline]
    fn from_f32(value: f32) -> f64 {
        f64::from(value)
    }

    #[inline]
    fn from_f64(value: f64) -> f64 {
        value
    }

    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
}

impl Element for Bf16 {
    const DTYPE: OutDtype = OutDtype::BFloat16;

    #[inline]
    fn from_f32(value: f32) -> Bf16 {
        Bf16::from_f32(value)
    }

    /// torch casts through float32, as `BFloat16(double)` does.
    #[inline]
    fn from_f64(value: f64) -> Bf16 {
        Bf16::from_f32(value as f32)
    }

    #[inline]
    fn to_f32(self) -> f32 {
        Bf16::to_f32(self)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(Bf16::to_f32(self))
    }
}

impl Element for F16 {
    const DTYPE: OutDtype = OutDtype::Float16;

    #[inline]
    fn from_f32(value: f32) -> F16 {
        F16::from_f32(value)
    }

    #[inline]
    fn from_f64(value: f64) -> F16 {
        F16::from_f32(value as f32)
    }

    #[inline]
    fn to_f32(self) -> f32 {
        F16::to_f32(self)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(F16::to_f32(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(values: &[f32]) -> Vec<u16> {
        values.iter().map(|v| f32_to_bf16_bits(*v)).collect()
    }

    #[test]
    fn bfloat16_rounds_to_nearest_even_like_torch() {
        // Ties go to the even neighbour, on either side of zero and at powers of two.
        let ties = [
            f32::from_bits(0x3f808000),
            f32::from_bits(0x3f818000),
            f32::from_bits(0x3f828000),
            f32::from_bits(0xbf808000),
            f32::from_bits(0xbf818000),
            f32::from_bits(0x3f7f8000),
        ];
        assert_eq!(
            bits(&ties),
            [0x3f80, 0x3f82, 0x3f82, 0xbf80, 0xbf82, 0x3f80]
        );
        // Just either side of a tie.
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f808001)), 0x3f81);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f807fff)), 0x3f80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0xbf808001)), 0xbf81);
        // Ends of the range: the largest float rounds up to infinity, tiny values to zero.
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7f80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x477fff00)), 0x4780);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(1)), 0x0000);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x80000001)), 0x8000);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16_bits(f32::NAN), 0xffff);
        assert_eq!(Bf16::from_f32(1.5).to_f32(), 1.5);
    }

    #[test]
    fn float16_rounds_to_nearest_even() {
        assert_eq!(F16::from_f32(f32::from_bits(0x3f801000)).0, 0x3c00);
        // 1 + 1.5 x 2^-10 sits exactly between 0x3c02 and 0x3c03: the even one wins.
        assert_eq!(F16::from_f32(f32::from_bits(0x3f803000)).0, 0x3c02);
        assert_eq!(F16::from_f32(f32::from_bits(0x3f801001)).0, 0x3c01);
        assert_eq!(F16::from_f32(f32::from_bits(0x477ff000)).0, 0x7c00);
        assert_eq!(F16::from_f32(f32::from_bits(0x33800000)).0, 0x0001);
        assert_eq!(F16::from_f32(f32::from_bits(0x33000000)).0, 0x0000);
        assert_eq!(F16::from_f32(-0.0).0, 0x8000);
        assert_eq!(F16(0x0001).to_f32(), 2f32.powi(-24));
    }
}
