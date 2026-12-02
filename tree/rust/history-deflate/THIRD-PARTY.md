# Third-party code in rust/history-deflate

- **libdeflate** (Eric Biggers), MIT licence, https://github.com/ebiggers/libdeflate. Compiled from source into
  `libhex_history_deflate.so` by the `libdeflate-sys` crate. Used only by the opt-in history codec `deflate-fast`
  (`GPUWM_HEX_HISTORY_CODEC=deflate-fast`); the default codec is the zlib HDF5 itself links.
  Copyright 2016 Eric Biggers. Permission is hereby granted, free of charge, to any person obtaining a copy of this
  software and associated documentation files (the "Software"), to deal in the Software without restriction, including
  without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
  Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The
  above copyright notice and this permission notice shall be included in all copies or substantial portions of the
  Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
- **libdeflate-sys** 1.26.1 (Adam Kewley), Apache-2.0, https://github.com/libdeflater/libdeflater.
