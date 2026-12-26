# Third-Party Notices — PiperPlus.Cli

PiperPlus.Cli embeds the following data files from
`src/rust/piper-plus-g2p/data/` as resources of `PiperPlus.Cli.dll`.

| Embedded file | License | Source | Purpose |
|---------------|---------|--------|---------|
| `cmudict_data.json` | BSD-style (CMU) | [CMU Pronouncing Dictionary v0.7a](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) | English word → ARPABET lookup |
| `pinyin_single.json` | MIT | [pypinyin](https://github.com/mozillazg/python-pinyin) | Chinese single character → pinyin |
| `pinyin_phrases.json` | MIT | [pypinyin](https://github.com/mozillazg/python-pinyin) | Chinese phrase → pinyin |

The NuGet dependencies (ONNX Runtime, DotNetG2P, System.CommandLine) carry
their own license files in their packages.

## CMU Pronouncing Dictionary License

> The Carnegie Mellon Pronouncing Dictionary [cmudict.0.7a]
> [...]
> Copyright (C) 1993-2008 Carnegie Mellon University. All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions
> are met:
>
> 1. Redistributions of source code must retain the above copyright
>    notice, this list of conditions and the following disclaimer.
>    The contents of this file are deemed to be source code.
> 2. Redistributions in binary form must reproduce the above copyright
>    notice, this list of conditions and the following disclaimer in
>    the documentation and/or other materials provided with the
>    distribution.
>
> THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY "AS IS" AND
> ANY EXPRESSED OR IMPLIED WARRANTIES ARE DISCLAIMED.

The JSON file is the NLTK `cmudict` corpus (cmudict.0.7a) as read by g2p-en.
It also carries the attribution that later CMU releases ask for:
"This product includes data from the Carnegie Mellon Pronouncing Dictionary,
which is freely available at <http://www.speech.cs.cmu.edu/cgi-bin/cmudict>."

## pypinyin License (MIT)

> Copyright (c) 2016 mozillazg, 闲耘 ([hotoo.cn@gmail.com](mailto:hotoo.cn@gmail.com))
>
> Permission is hereby granted, free of charge, to any person obtaining
> a copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to
> the following conditions:
>
> The above copyright notice and this permission notice shall be
> included in all copies or substantial portions of the Software.
