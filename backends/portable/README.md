# Portable backend package

Registers portable Q4_0 × Q8_0, Q8_0 × Q8_0, Q4_1 × Q8_1, and activation
quantizer candidates. It requires no native library or libcc. The Q4_0 candidate
is a thin row loop over the existing portable `dot-q4-q8`; it is not a new
numerical primitive. Loading does not apply any operation.
