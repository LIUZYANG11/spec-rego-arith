// L038-arith: Arithmetic: `+ - * / %` and unary minus, exact over arbitrary-precision numbers, set difference, the
// text of a result. Its row is in DESIGN.md "Leaves".
//
// OPA's topdown/arithmetic.go over math/big: each operand is read as a big.Float of 64 mantissa bits
// (builtins.NumberToFloat, a SetString on a zero-precision Float), the operation is rounded to those 64 bits
// to-nearest-even, and the result is written back by builtins.FloatToNumber: an integer as its exact digits,
// anything else as big.Float's Text('g', -1), the shortest decimal that reads back as the same 64-bit value,
// in exponent form when the decimal exponent is below -4 or at least 6. So 1/3 is 0.33333333333333333334,
// 1 - 0.9 is 0.10000000000000000002, and an integer past 64 bits is rounded before it is added. `rem` is the
// exception: its operands go through NumberToInt (the same 64-bit reading, then exact integer or an error)
// and big.Int's Rem, truncated toward zero. `minus` on two sets is the set difference.

import { builtinError, operandOf, operandTypeError } from '../core/operands.js';
import { decimalOf, num } from '../core/number.js';
import { defineBuiltin } from '../core/registry.js';
import { isNumber, isSet, setOf } from '../core/value.js';
import { SIMPLE_BUILTINS } from '../eval/eval/builtins.js';

// L005-eval answers these five names inside the evaluator as a stopgap (exact decimal, a double for a
// non-terminating quotient, no set difference) until this leaf lands; retire them so the builtin-table
// path, with output arguments and strict errors, calls the functions below, as L015-compare does.
for (const name of ['plus', 'minus', 'mul', 'div', 'rem']) SIMPLE_BUILTINS.delete(name);

const MIN_MANT = 1n << 63n;
const MAX_MANT = 1n << 64n;

// A big.Float of 64 bits: {sign, mant, exp} with value sign * mant * 2^exp, mant in [2^63, 2^64), or sign 0
// (mant 0) for zero, whose sign Go keeps but FloatToNumber writes as 0.
const ZERO = Object.freeze({ sign: 0, mant: 0n, exp: 0 });

function bitLen(n) {
  return n === 0n ? 0 : n.toString(2).length;
}

// The 64-bit rounding (to-nearest-even) of the positive rational numer/denom, times 2^exp, with `sticky`
// saying the true value is a hair above the rational (digits or bits dropped before this point).
function roundRational(numer, denom, exp, sticky = false) {
  if (numer === 0n) return ZERO;
  let shift = bitLen(numer) - bitLen(denom) - 63;
  let q;
  let r;
  let d;
  for (;;) {
    if (shift >= 0) {
      d = denom << BigInt(shift);
      q = numer / d;
      r = numer % d;
    } else {
      const scaled = numer << BigInt(-shift);
      d = denom;
      q = scaled / d;
      r = scaled % d;
    }
    if (q >= MAX_MANT) shift += 1;
    else if (q < MIN_MANT) shift -= 1;
    else break;
  }
  const twice = r * 2n;
  if (twice > d || (twice === d && (sticky || (q & 1n) === 1n))) {
    q += 1n;
    if (q === MAX_MANT) {
      q = MIN_MANT;
      shift += 1;
    }
  }
  return { mant: q, exp: exp + shift };
}

// A RegoNumber read as OPA reads it: decimal text rounded to 64 mantissa bits. Digits past the first 400
// significant ones can only break a tie, so they fold into the sticky bit.
function floatOf(n) {
  const dec = decimalOf(n);
  if (dec.sign === 0) return ZERO;
  const kept = dec.digits.slice(0, 400);
  const sticky = /[1-9]/.test(dec.digits.slice(400));
  // value = 0.digits * 10^dec.exp, so kept * 10^(dec.exp - kept.length), near enough with the sticky bit.
  const power = dec.exp - BigInt(kept.length);
  const digits = BigInt(kept);
  const rounded = power >= 0n
    ? roundRational(digits * 10n ** power, 1n, 0, sticky)
    : roundRational(digits, 10n ** -power, 0, sticky);
  return { sign: dec.sign, mant: rounded.mant, exp: rounded.exp };
}

function signed(sign, rounded) {
  return rounded.mant === 0n ? ZERO : { sign, mant: rounded.mant, exp: rounded.exp };
}

// a + b of two floats, exactly, then rounded. A side more than 200 exponent steps below the other can
// only break a tie, so it folds into the sticky bit instead of being aligned.
function addFloats(a, b) {
  if (a.sign === 0) return b;
  if (b.sign === 0) return a;
  if (Math.abs(a.exp - b.exp) > 200) {
    const big = a.exp > b.exp ? a : b;
    const small = a.exp > b.exp ? b : a;
    return signed(big.sign, roundRational(big.mant, 1n, big.exp, small.sign === big.sign));
  }
  const exp = Math.min(a.exp, b.exp);
  const sum = BigInt(a.sign) * (a.mant << BigInt(a.exp - exp))
    + BigInt(b.sign) * (b.mant << BigInt(b.exp - exp));
  if (sum === 0n) return ZERO;
  const sign = sum < 0n ? -1 : 1;
  return signed(sign, roundRational(sign < 0 ? -sum : sum, 1n, exp));
}

function negFloat(a) {
  return a.sign === 0 ? a : { sign: -a.sign, mant: a.mant, exp: a.exp };
}

function mulFloats(a, b) {
  if (a.sign === 0 || b.sign === 0) return ZERO;
  return signed(a.sign * b.sign, roundRational(a.mant * b.mant, 1n, a.exp + b.exp));
}

function divFloats(a, b) {
  if (a.sign === 0) return ZERO;
  return signed(a.sign * b.sign, roundRational(a.mant, b.mant, a.exp - b.exp));
}

// The integer this float is, or null when it is not an integer.
function intOf(f) {
  if (f.sign === 0) return 0n;
  if (f.exp >= 0) return BigInt(f.sign) * (f.mant << BigInt(f.exp));
  const drop = BigInt(-f.exp);
  if (drop >= 64n) return null;
  if ((f.mant & ((1n << drop) - 1n)) !== 0n) return null;
  return BigInt(f.sign) * (f.mant >> drop);
}

// Sign of value - 10^e for a positive float, exactly.
function cmpPow10(f, e) {
  let lhs = f.mant;
  let rhs = 1n;
  if (f.exp >= 0) lhs <<= BigInt(f.exp);
  else rhs <<= BigInt(-f.exp);
  if (e >= 0) rhs *= 10n ** BigInt(e);
  else lhs *= 10n ** BigInt(-e);
  return lhs < rhs ? -1 : lhs > rhs ? 1 : 0;
}

// The shortest decimal digits identifying this float at 64 bits: {digits, decExp} with the value near
// 0.digits * 10^decExp, digits without trailing zeros. Candidates around the correctly rounded decimal
// of each length are tried, closest first, until one reads back as this float.
function shortestDigits(f) {
  let decExp = Math.floor((f.exp + 63) * Math.log10(2)) + 1;
  while (cmpPow10(f, decExp - 1) < 0) decExp -= 1;
  while (cmpPow10(f, decExp) >= 0) decExp += 1;
  for (let len = 1; len <= 25; len += 1) {
    // The exact value scaled by 10^(len-decExp), as a rational.
    let numer = f.mant;
    let denom = 1n;
    if (f.exp >= 0) numer <<= BigInt(f.exp);
    else denom <<= BigInt(-f.exp);
    const power = decExp - len;
    if (power >= 0) denom *= 10n ** BigInt(power);
    else numer *= 10n ** BigInt(-power);
    const base = numer / denom;
    const rem = numer % denom;
    const order = rem * 2n >= denom
      ? [base + 1n, base, base + 2n, base - 1n]
      : [base, base + 1n, base - 1n, base + 2n];
    for (const cand of order) {
      const found = candidateDigits(cand, len, decExp, f);
      if (found !== null) return found;
    }
  }
  return { digits: '1', decExp };
}

// {digits, decExp} when the len-digit integer cand, at this decExp, reads back as f; else null.
function candidateDigits(cand, len, decExp, f) {
  if (cand <= 0n) return null;
  let digits = cand.toString();
  let exp = decExp;
  if (digits.length > len) {
    digits = '1';
    exp = decExp + 1;
  }
  if (digits.length < len) return null;
  const trimmed = digits.replace(/0+$/, '') || '0';
  const power = exp - trimmed.length;
  const back = power >= 0
    ? roundRational(BigInt(trimmed) * 10n ** BigInt(power), 1n, 0)
    : roundRational(BigInt(trimmed), 10n ** BigInt(-power), 0);
  return back.mant === f.mant && back.exp === f.exp ? { digits: trimmed, decExp: exp } : null;
}

// builtins.FloatToNumber: integer digits, else Text('g', -1).
function numberOf(f) {
  if (f.sign === 0) return num('0');
  const integer = intOf(f);
  if (integer !== null) return num(integer.toString());
  const { digits, decExp } = shortestDigits(f);
  const exp = decExp - 1;
  let text;
  if (exp < -4 || exp >= 6) {
    const mant = digits.length === 1 ? digits : `${digits[0]}.${digits.slice(1)}`;
    text = `${mant}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`;
  } else if (decExp <= 0) {
    text = `0.${'0'.repeat(-decExp)}${digits}`;
  } else if (decExp >= digits.length) {
    text = digits + '0'.repeat(decExp - digits.length);
  } else {
    text = `${digits.slice(0, decExp)}.${digits.slice(decExp)}`;
  }
  return num(f.sign < 0 ? `-${text}` : text);
}

function arith2(name, fn) {
  return ([a, b]) => {
    operandOf(name, 1, a, 'number');
    operandOf(name, 2, b, 'number');
    return numberOf(fn(floatOf(a), floatOf(b)));
  };
}

defineBuiltin('plus', { fn: arith2('plus', addFloats) });
defineBuiltin('mul', { fn: arith2('mul', mulFloats) });

defineBuiltin('minus', {
  fn: ([a, b]) => {
    if (isNumber(a)) {
      operandOf('minus', 2, b, 'number');
      return numberOf(addFloats(floatOf(a), negFloat(floatOf(b))));
    }
    if (isSet(a)) {
      operandOf('minus', 2, b, 'set');
      return setOf([...a.values()].filter((v) => !b.has(v)));
    }
    throw operandTypeError('minus', 1, a, 'number', 'set');
  },
});

defineBuiltin('div', {
  fn: ([a, b]) => {
    operandOf('div', 1, a, 'number');
    operandOf('div', 2, b, 'number');
    const fb = floatOf(b);
    if (fb.sign === 0) throw builtinError('div', 'divide by zero');
    return numberOf(divFloats(floatOf(a), fb));
  },
});

defineBuiltin('rem', {
  fn: ([a, b]) => {
    operandOf('rem', 1, a, 'number');
    operandOf('rem', 2, b, 'number');
    const ia = intOf(floatOf(a));
    const ib = intOf(floatOf(b));
    if (ia === null || ib === null) throw builtinError('rem', 'modulo on floating-point number');
    if (ib === 0n) throw builtinError('rem', 'modulo by zero');
    return num((ia % ib).toString());
  },
});

// add(a, b): the RegoNumber a + b.
export function add(a, b) {
  return numberOf(addFloats(floatOf(a), floatOf(b)));
}

// subtract(a, b): the RegoNumber a - b.
export function subtract(a, b) {
  return numberOf(addFloats(floatOf(a), negFloat(floatOf(b))));
}

// multiply(a, b): the RegoNumber a * b.
export function multiply(a, b) {
  return numberOf(mulFloats(floatOf(a), floatOf(b)));
}

// divide(a, b): the RegoNumber a / b; throws div's errors.
export function divide(a, b) {
  const fb = floatOf(b);
  if (fb.sign === 0) throw builtinError('div', 'divide by zero');
  return numberOf(divFloats(floatOf(a), fb));
}
