# core — Runtime and Platform Layer

English | [简体中文](README.md)

[byte_ranges.h](byte_ranges.h) provides algorithm-independent validation helpers. `MakeRange` constructs a half-open byte range from a pointer and length, checking for null pointers and address overflow. `Overlaps` detects overlap between two nonempty ranges. `AllZero` checks whether every word in a fixed-length array of 64-bit integers is zero.
