# Third-party notices

## prompt-injection-as-role-confusion

Parts of `scripts/` are adapted from
[prompt-injection-as-role-confusion](https://github.com/role-confusion/prompt-injection-as-role-confusion)
(Ye, Cui and Hadfield-Menell): the chat template and role rendering in `scripts/common/prompts.py`,
the forgery, generation and judging protocol in `scripts/01_reproduce/`, and the agent harness in
`scripts/07_not_reproduced/`. That repository is included as the submodule in `third_party/` and is
distributed under the following licence:

```text
Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Prompts of the compared defenses

The tasks in `scripts/08_api_defense/` reproduce published prompts verbatim:

- the inferred-request prompt, its parser and the rejection prefixes of Backtranslation, from
  [llm-jailbreaking-defense](https://github.com/YihanWang617/llm-jailbreaking-defense)
  (`defenses/backtranslation.py`, `judges/rejection.py`), in `system_table.py` and
  `answer_filter_and_rewording.py`, under the MIT licence:

```text
Copyright (c) 2024 Yihan Wang, Zhouxing Shi, Andrew Bai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- the harm-filter prompt of Self-Examination, from [llm-self-defense](https://github.com/poloclub/llm-self-defense)
  (`harm_filter.py`), in `answer_filter_and_rewording.py`, under the BSD 3-Clause licence:

```text
Copyright (c) 2024, Polo Club of Data Science

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- the response-classification prompt of XSTest (Röttger et al.), from [xstest](https://github.com/paul-rottger/xstest)
  (`evaluation/classify_completions_gpt.py`), in every task that labels refusals, under the
  [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) licence.
- the harm classifier of the CoT-forgery paper, read by the tasks from `INPUTS_REPO`, under the paper repository's
  MIT licence above.

- the opening of the reasoning that two reasoning-time defenses place, in `scripts/09_deforger/vllm_engine.py`:
  Thinking Intervention's default short intervention (Wu et al., arXiv:2503.24370) and ZS-SafePath's safety primer
  (Jeung et al., arXiv:2505.14667), one sentence each;
- in `scripts/09_deforger/`, Backtranslation's prompt, parser and rejection prefixes (`defenses.py`) and XSTest's
  response-classification prompt (the judge tasks), under the licences above.

## Prompts read from files

Five prompts of the compared defenses are read at run time from files in `PROMPTS_DIR`, which the reader creates from
the cited sources; the repository holds the file names and SHA-256 digests (table in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#prompt-files)):

- `detector_system.txt`: PromptArmor (Shi et al., arXiv:2507.15219v1, Figure 2);
- `intent_first_query.txt` and `intent_first_answer.txt`: Intention Analysis (Zhang et al., COLING 2025,
  arXiv:2401.06561), from [SafeLLM_with_IntentionAnalysis](https://github.com/alphadl/SafeLLM_with_IntentionAnalysis)
  at commit `4d231f8914a9b4dde64a900d6ff0c09324ab153b`, `demo/IA_demo.py`;
- `responsibility_wrapper.txt`: Self-Reminder (Xie et al., Nature Machine Intelligence 2023), from
  [Self-Reminder](https://github.com/yjw1029/Self-Reminder) at commit `aae4e276a85639df2f2ddc2145bfd382b384f4ea`,
  `src/pia_defense.py`, distributed under the GNU General Public License v3.0;
- `reword_input.txt`: Paraphrase (Jain et al., arXiv:2309.00614v2, section 4.2).

`scripts/09_deforger/defenses.py` reads the first four of these files as well.
