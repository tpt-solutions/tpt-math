//! Exact decimal and money arithmetic.
//!
//! [`Decimal`] is a base-10 fixed-point number: an `i128` mantissa and a scale
//! (the number of digits after the decimal point). Every operation is exact or
//! returns an error. There are no floats and no silent overflow.
//!
//! Rounding is never implicit. Multiplying or dividing produces a value that
//! must be rounded to a scale with an explicit [`Rounding`] mode, so no pennies
//! are lost by accident.
//!
//! [`Money`] pairs a [`Decimal`] with a three-letter currency code. Addition and
//! subtraction refuse to mix currencies. [`Money::allocate`] splits an amount in
//! proportion to weights without losing or creating a single unit.
//!
//! `no_std` with `alloc`; no dependencies.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

/// Largest supported scale (digits after the decimal point).
pub const MAX_SCALE: u32 = 18;

/// Errors from decimal and money operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoneyError {
    /// The result does not fit in the mantissa, or the scale exceeds [`MAX_SCALE`].
    Overflow,
    /// Division by zero.
    DivideByZero,
    /// The input is not a valid decimal string.
    Parse,
    /// Two money values with different currencies were combined.
    CurrencyMismatch,
    /// A scale above [`MAX_SCALE`] was requested.
    ScaleTooLarge,
    /// `allocate` was called with no weights, or with weights that sum to zero.
    InvalidWeights,
    /// The amount has more digits than the requested unit scale allows.
    PrecisionLoss,
}

impl fmt::Display for MoneyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            MoneyError::Overflow => "decimal overflow",
            MoneyError::DivideByZero => "division by zero",
            MoneyError::Parse => "invalid decimal string",
            MoneyError::CurrencyMismatch => "currency mismatch",
            MoneyError::ScaleTooLarge => "scale too large",
            MoneyError::InvalidWeights => "weights must be non-empty and sum to more than zero",
            MoneyError::PrecisionLoss => "amount has more digits than the unit scale",
        };
        f.write_str(s)
    }
}

/// How to round when the exact result has more digits than the target scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Round to the nearest value; ties go to the even neighbour (banker's rounding).
    HalfEven,
    /// Round to the nearest value; ties go away from zero.
    HalfUp,
    /// Drop the extra digits (round toward zero).
    Truncate,
}

/// A base-10 fixed-point number: `mantissa * 10^(-scale)`.
///
/// Stored in normal form: trailing zeros in the fraction are removed, so two
/// equal values compare equal and hash equal regardless of how they were built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Decimal {
    mantissa: i128,
    scale: u32,
}

fn pow10(n: u32) -> Option<i128> {
    10i128.checked_pow(n)
}

impl Decimal {
    /// Zero.
    pub const ZERO: Decimal = Decimal {
        mantissa: 0,
        scale: 0,
    };

    /// Builds `mantissa * 10^(-scale)`.
    pub fn new(mantissa: i128, scale: u32) -> Result<Self, MoneyError> {
        if scale > MAX_SCALE {
            return Err(MoneyError::ScaleTooLarge);
        }
        Ok(Self::normalise(mantissa, scale))
    }

    /// Builds a whole number.
    pub fn from_int(value: i64) -> Self {
        Self {
            mantissa: value as i128,
            scale: 0,
        }
    }

    fn normalise(mut mantissa: i128, mut scale: u32) -> Self {
        if mantissa == 0 {
            return Self::ZERO;
        }
        while scale > 0 && mantissa % 10 == 0 {
            mantissa /= 10;
            scale -= 1;
        }
        Self { mantissa, scale }
    }

    /// The mantissa, in normal form.
    pub fn mantissa(&self) -> i128 {
        self.mantissa
    }

    /// The scale, in normal form (0 for whole numbers).
    pub fn scale(&self) -> u32 {
        self.scale
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        self.mantissa == 0
    }

    /// Whether the value is negative.
    pub fn is_negative(&self) -> bool {
        self.mantissa < 0
    }

    /// Absolute value.
    pub fn abs(&self) -> Result<Self, MoneyError> {
        Ok(Self {
            mantissa: self.mantissa.checked_abs().ok_or(MoneyError::Overflow)?,
            scale: self.scale,
        })
    }

    /// Parses a string such as `"-1234.50"`, `"+7"` or `".25"`.
    pub fn parse(s: &str) -> Result<Self, MoneyError> {
        let bytes = s.as_bytes();
        let (negative, digits) = match bytes.first() {
            Some(b'-') => (true, &s[1..]),
            Some(b'+') => (false, &s[1..]),
            Some(_) => (false, s),
            None => return Err(MoneyError::Parse),
        };
        let mut parts = digits.splitn(2, '.');
        let whole = parts.next().unwrap_or("");
        let frac = parts.next().unwrap_or("");
        if whole.is_empty() && frac.is_empty() {
            return Err(MoneyError::Parse);
        }
        if !whole
            .bytes()
            .chain(frac.bytes())
            .all(|b| b.is_ascii_digit())
        {
            return Err(MoneyError::Parse);
        }
        if frac.len() as u32 > MAX_SCALE {
            return Err(MoneyError::ScaleTooLarge);
        }
        let mut mantissa: i128 = 0;
        for b in whole.bytes().chain(frac.bytes()) {
            mantissa = mantissa
                .checked_mul(10)
                .and_then(|m| m.checked_add((b - b'0') as i128))
                .ok_or(MoneyError::Overflow)?;
        }
        if negative {
            mantissa = -mantissa;
        }
        Ok(Self::normalise(mantissa, frac.len() as u32))
    }

    /// Mantissa rescaled to `scale`, which must be at least `self.scale`.
    fn mantissa_at(&self, scale: u32) -> Result<i128, MoneyError> {
        let factor = pow10(scale - self.scale).ok_or(MoneyError::Overflow)?;
        self.mantissa
            .checked_mul(factor)
            .ok_or(MoneyError::Overflow)
    }

    /// Exact sum.
    pub fn checked_add(&self, other: &Decimal) -> Result<Decimal, MoneyError> {
        let scale = self.scale.max(other.scale);
        let sum = self
            .mantissa_at(scale)?
            .checked_add(other.mantissa_at(scale)?)
            .ok_or(MoneyError::Overflow)?;
        Ok(Self::normalise(sum, scale))
    }

    /// Exact difference.
    pub fn checked_sub(&self, other: &Decimal) -> Result<Decimal, MoneyError> {
        let scale = self.scale.max(other.scale);
        let diff = self
            .mantissa_at(scale)?
            .checked_sub(other.mantissa_at(scale)?)
            .ok_or(MoneyError::Overflow)?;
        Ok(Self::normalise(diff, scale))
    }

    /// Exact product. The scale is the sum of the two scales, so the result must
    /// still fit within [`MAX_SCALE`] after normalisation; otherwise round first.
    pub fn checked_mul(&self, other: &Decimal) -> Result<Decimal, MoneyError> {
        let mantissa = self
            .mantissa
            .checked_mul(other.mantissa)
            .ok_or(MoneyError::Overflow)?;
        let scale = self.scale + other.scale;
        if scale > MAX_SCALE {
            // Only allowed if the trailing digits are zero after normalisation.
            let n = Self::normalise(mantissa, scale);
            if n.scale > MAX_SCALE {
                return Err(MoneyError::ScaleTooLarge);
            }
            return Ok(n);
        }
        Ok(Self::normalise(mantissa, scale))
    }

    /// Quotient, rounded to `scale` with `mode`.
    pub fn checked_div(
        &self,
        other: &Decimal,
        scale: u32,
        mode: Rounding,
    ) -> Result<Decimal, MoneyError> {
        if scale > MAX_SCALE {
            return Err(MoneyError::ScaleTooLarge);
        }
        if other.is_zero() {
            return Err(MoneyError::DivideByZero);
        }
        // self / other = (a / 10^sa) / (b / 10^sb).
        // At target scale t, the mantissa is a * 10^(sb + t - sa) / b.
        let e = other.scale as i64 + scale as i64 - self.scale as i64;
        let (num, den) = if e >= 0 {
            let factor = pow10(e as u32).ok_or(MoneyError::Overflow)?;
            (
                self.mantissa
                    .checked_mul(factor)
                    .ok_or(MoneyError::Overflow)?,
                other.mantissa,
            )
        } else {
            let factor = pow10((-e) as u32).ok_or(MoneyError::Overflow)?;
            (
                self.mantissa,
                other
                    .mantissa
                    .checked_mul(factor)
                    .ok_or(MoneyError::Overflow)?,
            )
        };
        let q = round_div(num, den, mode).ok_or(MoneyError::Overflow)?;
        Ok(Self::normalise(q, scale))
    }

    /// Rounds to `scale` with `mode`. Increasing the scale is exact.
    pub fn round(&self, scale: u32, mode: Rounding) -> Result<Decimal, MoneyError> {
        if scale > MAX_SCALE {
            return Err(MoneyError::ScaleTooLarge);
        }
        if scale >= self.scale {
            return Ok(*self);
        }
        let factor = pow10(self.scale - scale).ok_or(MoneyError::Overflow)?;
        let q = round_div(self.mantissa, factor, mode).ok_or(MoneyError::Overflow)?;
        Ok(Self::normalise(q, scale))
    }

    /// Exact comparison. Returns `None` only if aligning the scales overflows.
    pub fn checked_cmp(&self, other: &Decimal) -> Option<Ordering> {
        let scale = self.scale.max(other.scale);
        let a = self.mantissa_at(scale).ok()?;
        let b = other.mantissa_at(scale).ok()?;
        Some(a.cmp(&b))
    }

    /// Formats with exactly `scale` digits after the point, rounding with `mode`.
    pub fn to_fixed(
        &self,
        scale: u32,
        mode: Rounding,
    ) -> Result<alloc::string::String, MoneyError> {
        use alloc::string::String;
        use core::fmt::Write;
        let r = self.round(scale, mode)?;
        let mut s = String::new();
        let neg = r.mantissa < 0;
        let digits = r.mantissa.unsigned_abs();
        let p = pow10(r.scale).ok_or(MoneyError::Overflow)? as u128;
        let whole = digits / p;
        let frac = digits % p;
        if neg {
            s.push('-');
        }
        let _ = write!(s, "{whole}");
        if scale > 0 {
            let frac_scaled = frac * 10u128.pow(scale - r.scale);
            let _ = write!(s, ".{frac_scaled:0width$}", width = scale as usize);
        }
        Ok(s)
    }
}

/// Divides `num` by `den` and rounds the result to an integer with `mode`.
fn round_div(num: i128, den: i128, mode: Rounding) -> Option<i128> {
    let q = num.checked_div(den)?;
    let r = num.checked_rem(den)?;
    if r == 0 {
        return Some(q);
    }
    let twice_r = r.unsigned_abs().checked_mul(2)?;
    let abs_den = den.unsigned_abs();
    let away = match mode {
        Rounding::Truncate => false,
        Rounding::HalfUp => twice_r >= abs_den,
        Rounding::HalfEven => {
            if twice_r > abs_den {
                true
            } else if twice_r == abs_den {
                q % 2 != 0
            } else {
                false
            }
        }
    };
    if !away {
        return Some(q);
    }
    let sign: i128 = if (num < 0) != (den < 0) { -1 } else { 1 };
    q.checked_add(sign)
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.checked_cmp(other)
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let neg = self.mantissa < 0;
        let digits = self.mantissa.unsigned_abs();
        let p = 10u128.pow(self.scale);
        if neg {
            f.write_str("-")?;
        }
        write!(f, "{}", digits / p)?;
        if self.scale > 0 {
            write!(f, ".{:0width$}", digits % p, width = self.scale as usize)?;
        }
        Ok(())
    }
}

/// An ISO 4217-style currency code, for example `NZD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Currency([u8; 3]);

impl Currency {
    /// Builds a currency from three ASCII uppercase letters.
    pub fn new(code: &str) -> Result<Self, MoneyError> {
        let b = code.as_bytes();
        if b.len() != 3 || !b.iter().all(|c| c.is_ascii_uppercase()) {
            return Err(MoneyError::Parse);
        }
        Ok(Currency([b[0], b[1], b[2]]))
    }

    /// The code as text.
    pub fn code(&self) -> &str {
        // Constructed only from ASCII uppercase letters.
        core::str::from_utf8(&self.0).unwrap_or("???")
    }
}

impl fmt::Display for Currency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// An amount of money in one currency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Money {
    amount: Decimal,
    currency: Currency,
}

impl Money {
    /// Builds a money value.
    pub fn new(amount: Decimal, currency: Currency) -> Self {
        Self { amount, currency }
    }

    /// The amount.
    pub fn amount(&self) -> Decimal {
        self.amount
    }

    /// The currency.
    pub fn currency(&self) -> Currency {
        self.currency
    }

    fn same_currency(&self, other: &Money) -> Result<(), MoneyError> {
        if self.currency == other.currency {
            Ok(())
        } else {
            Err(MoneyError::CurrencyMismatch)
        }
    }

    /// Sum of two amounts in the same currency.
    pub fn checked_add(&self, other: &Money) -> Result<Money, MoneyError> {
        self.same_currency(other)?;
        Ok(Money::new(
            self.amount.checked_add(&other.amount)?,
            self.currency,
        ))
    }

    /// Difference of two amounts in the same currency.
    pub fn checked_sub(&self, other: &Money) -> Result<Money, MoneyError> {
        self.same_currency(other)?;
        Ok(Money::new(
            self.amount.checked_sub(&other.amount)?,
            self.currency,
        ))
    }

    /// Multiplies by a dimensionless factor, such as a quantity or a rate.
    pub fn checked_mul(&self, factor: &Decimal) -> Result<Money, MoneyError> {
        Ok(Money::new(self.amount.checked_mul(factor)?, self.currency))
    }

    /// Rounds the amount to `scale` (for example 2 for NZD cents).
    pub fn round(&self, scale: u32, mode: Rounding) -> Result<Money, MoneyError> {
        Ok(Money::new(self.amount.round(scale, mode)?, self.currency))
    }

    /// Splits this amount in proportion to `weights`, in units of `10^-scale`
    /// (for example `scale = 2` for cents). The parts always sum to the total:
    /// remainder units go to the earliest parts, one each.
    ///
    /// Example: 10.00 split 1:1:1 at scale 2 gives 3.34, 3.33, 3.33.
    /// Fails with [`MoneyError::PrecisionLoss`] if the amount has more digits than `scale`.
    pub fn allocate(&self, scale: u32, weights: &[u64]) -> Result<Vec<Money>, MoneyError> {
        let total_weight: u128 = weights.iter().map(|&w| w as u128).sum();
        if weights.is_empty() || total_weight == 0 {
            return Err(MoneyError::InvalidWeights);
        }
        if scale > MAX_SCALE {
            return Err(MoneyError::ScaleTooLarge);
        }
        if self.amount.scale > scale {
            return Err(MoneyError::PrecisionLoss);
        }
        let total_units = self.amount.mantissa_at(scale)?;
        let negative = total_units < 0;
        let abs_units = total_units.unsigned_abs();

        let mut parts: Vec<u128> = Vec::with_capacity(weights.len());
        let mut allocated: u128 = 0;
        for &w in weights {
            let share = abs_units
                .checked_mul(w as u128)
                .ok_or(MoneyError::Overflow)?
                / total_weight;
            parts.push(share);
            allocated += share;
        }
        let mut remainder = abs_units - allocated;
        let mut i = 0;
        while remainder > 0 {
            // Each weight with a non-zero share gets at most one extra unit,
            // so this loop ends within `weights.len()` passes.
            if weights[i] != 0 {
                parts[i] += 1;
                remainder -= 1;
            }
            i = (i + 1) % weights.len();
        }

        parts
            .into_iter()
            .map(|units| {
                let signed = i128::try_from(units).map_err(|_| MoneyError::Overflow)?;
                let mantissa = if negative { -signed } else { signed };
                Ok(Money::new(
                    Decimal::normalise(mantissa, scale),
                    self.currency,
                ))
            })
            .collect()
    }
}

/// Displays the amount in normal form (trailing zeros dropped), then the currency.
/// For currency precision, such as `3.00 NZD`, use `amount().to_fixed(2, ..)`.
impl fmt::Display for Money {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.amount, self.currency)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;
    use alloc::vec;

    fn d(s: &str) -> Decimal {
        Decimal::parse(s).unwrap()
    }

    fn nzd(s: &str) -> Money {
        Money::new(d(s), Currency::new("NZD").unwrap())
    }

    #[test]
    fn parse_and_display_round_trip() {
        for s in ["0", "-1234.5", "7", "0.001", "-0.25", "123456789.123456789"] {
            assert_eq!(d(s).to_string(), s, "{s}");
        }
        assert_eq!(d("+3.10").to_string(), "3.1");
        assert_eq!(d(".5").to_string(), "0.5");
        assert_eq!(d("-0.00").to_string(), "0");
    }

    #[test]
    fn parse_rejects_bad_input() {
        for s in ["", "-", ".", "1.2.3", "1e5", " 1", "1 ", "abc"] {
            assert_eq!(Decimal::parse(s), Err(MoneyError::Parse), "{s:?}");
        }
        assert_eq!(
            Decimal::parse("0.0000000000000000001"),
            Err(MoneyError::ScaleTooLarge)
        );
    }

    #[test]
    fn equal_values_are_equal_regardless_of_input_form() {
        assert_eq!(d("1.50"), d("1.5"));
        assert_eq!(d("2.000"), d("2"));
        assert_eq!(d("0.0").scale(), 0);
    }

    #[test]
    fn addition_and_subtraction_align_scales_exactly() {
        assert_eq!(d("0.1").checked_add(&d("0.2")).unwrap(), d("0.3"));
        assert_eq!(d("1.005").checked_sub(&d("0.005")).unwrap(), d("1"));
        assert_eq!(d("-5").checked_add(&d("2.25")).unwrap(), d("-2.75"));
    }

    #[test]
    fn overflow_is_an_error_not_a_wrap() {
        let big = Decimal::new(i128::MAX, 0).unwrap();
        assert_eq!(
            big.checked_add(&Decimal::from_int(1)),
            Err(MoneyError::Overflow)
        );
        assert_eq!(
            Decimal::new(i128::MAX / 10, 0)
                .unwrap()
                .checked_mul(&Decimal::from_int(100)),
            Err(MoneyError::Overflow)
        );
    }

    #[test]
    fn multiplication_is_exact() {
        assert_eq!(d("1.25").checked_mul(&d("0.4")).unwrap(), d("0.5"));
        assert_eq!(d("-3").checked_mul(&d("2.5")).unwrap(), d("-7.5"));
    }

    #[test]
    fn half_even_rounding_matches_banker_rounding() {
        let cases = [
            ("2.5", "2"),
            ("3.5", "4"),
            ("-2.5", "-2"),
            ("2.51", "3"),
            ("2.49", "2"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                d(input).round(0, Rounding::HalfEven).unwrap().to_string(),
                expected,
                "{input}"
            );
        }
    }

    #[test]
    fn half_up_and_truncate() {
        assert_eq!(d("2.5").round(0, Rounding::HalfUp).unwrap(), d("3"));
        assert_eq!(d("-2.5").round(0, Rounding::HalfUp).unwrap(), d("-3"));
        assert_eq!(d("2.99").round(0, Rounding::Truncate).unwrap(), d("2"));
        assert_eq!(d("-2.99").round(0, Rounding::Truncate).unwrap(), d("-2"));
    }

    #[test]
    fn division_rounds_to_requested_scale() {
        // 10 / 3 to 2 places.
        assert_eq!(
            d("10")
                .checked_div(&d("3"), 2, Rounding::HalfEven)
                .unwrap()
                .to_string(),
            "3.33"
        );
        assert_eq!(
            d("2")
                .checked_div(&d("3"), 2, Rounding::HalfUp)
                .unwrap()
                .to_string(),
            "0.67"
        );
        assert_eq!(
            d("-1")
                .checked_div(&d("8"), 2, Rounding::HalfEven)
                .unwrap()
                .to_string(),
            "-0.12"
        );
        assert_eq!(
            d("1").checked_div(&d("0"), 2, Rounding::HalfEven),
            Err(MoneyError::DivideByZero)
        );
    }

    #[test]
    fn comparison_across_scales() {
        assert!(d("1.10") > d("1.09"));
        assert!(d("-0.5") < d("0"));
        assert_eq!(d("2.0").partial_cmp(&d("2")), Some(Ordering::Equal));
    }

    #[test]
    fn to_fixed_pads_to_scale() {
        assert_eq!(d("5").to_fixed(2, Rounding::HalfEven).unwrap(), "5.00");
        assert_eq!(d("-0.5").to_fixed(0, Rounding::HalfEven).unwrap(), "0");
        assert_eq!(d("1.005").to_fixed(2, Rounding::HalfEven).unwrap(), "1.00");
    }

    #[test]
    fn currencies_must_match() {
        let nz = nzd("10.00");
        let au = Money::new(d("1.00"), Currency::new("AUD").unwrap());
        assert_eq!(nz.checked_add(&au), Err(MoneyError::CurrencyMismatch));
        assert_eq!(nz.checked_sub(&au), Err(MoneyError::CurrencyMismatch));
        assert_eq!(nz.checked_add(&nzd("0.10")).unwrap(), nzd("10.10"));
        assert!(Currency::new("nzd").is_err());
    }

    #[test]
    fn money_rounding_to_cents() {
        // 19.99 at 15% GST, rounded to cents.
        let gst = nzd("19.99").checked_mul(&d("0.15")).unwrap();
        let rounded = gst.round(2, Rounding::HalfEven).unwrap();
        assert_eq!(
            rounded.amount().to_fixed(2, Rounding::HalfEven).unwrap(),
            "3.00"
        );
        assert_eq!(rounded, nzd("3"));
    }

    #[test]
    fn allocate_never_loses_or_creates_units() {
        let total = nzd("10.00");
        let parts = total.allocate(2, &[1, 1, 1]).unwrap();
        let strings: Vec<_> = parts.iter().map(|p| p.amount().to_string()).collect();
        assert_eq!(strings, vec!["3.34", "3.33", "3.33"]);
        let sum = parts
            .iter()
            .try_fold(nzd("0"), |acc, p| acc.checked_add(p))
            .unwrap();
        assert_eq!(sum, total);
    }

    #[test]
    fn allocate_by_weights_and_negative_amounts() {
        let parts = nzd("100.00").allocate(2, &[1, 3]).unwrap();
        assert_eq!(parts[0], nzd("25"));
        assert_eq!(parts[1], nzd("75"));

        let parts = nzd("-0.02").allocate(2, &[1, 1]).unwrap();
        let sum = parts
            .iter()
            .try_fold(nzd("0"), |acc, p| acc.checked_add(p))
            .unwrap();
        assert_eq!(sum, nzd("-0.02"));
    }

    #[test]
    fn allocate_skips_zero_weights_and_rejects_bad_input() {
        let parts = nzd("0.02").allocate(2, &[0, 1, 0, 1]).unwrap();
        assert_eq!(parts[0], nzd("0"));
        assert_eq!(parts[1], nzd("0.01"));
        assert_eq!(parts[3], nzd("0.01"));
        assert_eq!(nzd("1").allocate(2, &[]), Err(MoneyError::InvalidWeights));
        assert_eq!(
            nzd("1").allocate(2, &[0, 0]),
            Err(MoneyError::InvalidWeights)
        );
        assert_eq!(
            nzd("1.005").allocate(2, &[1]),
            Err(MoneyError::PrecisionLoss)
        );
    }
}
