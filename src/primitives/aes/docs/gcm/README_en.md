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
| key | Input | Pre-expanded AES-128 round keys: 176 bytes for 11 rounds (44 uint32_t values). | UINT8 | ND |
| nonce | Input | 12-byte nonce (IV) used to construct the initial GCM counter value. | UINT8 | ND |
| aad | Input | Additional authenticated data (AAD), up to 32 bytes. | UINT8 | ND |
| output | Output | AES-128-GCM ciphertext followed by a 16-byte authentication tag. The ciphertext length is rounded up to a multiple of 512 bytes; the total length is the rounded length + 16. | UINT8 | ND |

## Constraints

1. `input` may be empty or have any length up to 4,294,966,784 bytes so that the length, rounded up to a multiple of 512 bytes, fits in the 32-bit device metadata. GCM authenticates the real message length: the final partial block is zero-padded for GHASH and the length block uses the real ciphertext bit length. The 16-byte tag is written at the 512-aligned ciphertext length; the alignment padding is not authenticated. Messages whose length is already a multiple of 2560 bytes keep the same tag, and other lengths follow standard GCM.
2. The `key` input must contain at least 176 bytes, including all 11 rounds of expanded AES round keys.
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
