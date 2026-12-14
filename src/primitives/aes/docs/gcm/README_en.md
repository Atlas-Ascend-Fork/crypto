# AES-128-GCM

English | [简体中文](README.md)

## Supported Products

| Product | Supported |
| ---- | :----:|
|Atlas A2 training series / Atlas A2 inference series|√|

## Function

- Operator function: perform AES-128-GCM authenticated encryption.

- Formula:

$$
\text{output} = \text{AES-128-GCM}(\text{input}, \text{key}, \text{nonce}, \text{aad})
$$

## Parameters

| Parameter | Input / Output / Attribute | Description | Data Type | Format |
| --- | --- | --- | --- | --- |
| input | Input | Plaintext input for AES-128-GCM encryption. | UINT8 | ND |
| key | Input | Pre-expanded AES-128 round keys: 11 keys of 16 bytes each, including the initial round key (176 bytes total). | UINT8 | ND |
| nonce | Input | 12-byte nonce (IV) used to construct the initial GCM counter value. | UINT8 | ND |
| aad | Input | Additional authenticated data (AAD), up to 32 bytes. | UINT8 | ND |
| output | Output | The first `len(input)` bytes contain the ciphertext. The 16-byte tag begins at `len(input)` rounded up to a multiple of 512 bytes. | UINT8 | ND |

## Constraints

1. `input` may be empty or have any length up to 4,294,966,784 bytes so that the length, rounded up to a multiple of 512 bytes, fits in the 32-bit device metadata. GCM authenticates the real message length: the final partial block is zero-padded for GHASH and the length block uses the real ciphertext bit length. The 16-byte tag is written at the 512-aligned ciphertext length; the alignment padding is not authenticated.
2. The `key` input must contain at least 176 bytes, including all 11 round keys.
3. The `nonce` input must contain at least 12 bytes.
4. The `aad` input must contain no more than 32 bytes.
5. The total `output` length is the padded ciphertext length plus the 16-byte authentication tag.

## Contributions

| Contributor | Organization | Operator | Date | Contribution |
| ---- | ---- | ---- | ---- | ---- |
| 汤佳琪 | Prof. Hongzhi Zhao's team, Beijing Jiaotong University | AES-128-GCM | 2026/06/16 | Adapted the AES-128-GCM operator for the open-source repository |
| 范志鹏 | Prof. Hongzhi Zhao's team, Beijing Jiaotong University | AES-128-GCM | 2026/06/16 | Adapted the AES-128-GCM operator for the open-source repository |
| 韩智惟 | Prof. Hongzhi Zhao's team, Beijing Jiaotong University | AES-128-GCM | 2026/06/16 | Adapted the AES-128-GCM operator for the open-source repository |
|  张昕  | Prof. Hongzhi Zhao's team, Beijing Jiaotong University | AES-128-GCM | 2026/06/16 | Adapted the AES-128-GCM operator for the open-source repository |
