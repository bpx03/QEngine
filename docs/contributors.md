# Contributors

Releases land in this repository as single commits, so the history does not show everybody who helped. These people did:
their code, ideas, reports and tests are in the engine. Both lists are in the order of the first contribution, here or on
[club-3090](https://github.com/noonghunna/club-3090). Thank you!

**Code**

- [lh2892](https://github.com/lh2892): the 6-bit n-gram table, which saves 12.8 GB of RAM on Flash-Next
  ([#56](https://github.com/bpx03/QEngine/pull/56)), and the idea of INT8 weights for the 27B
  ([#1](https://github.com/bpx03/QEngine/pull/1))
- [noonghunna](https://github.com/noonghunna): the converter for AutoRound exports of Qwen4-35B-A3B, in 2.3.0
  ([#76](https://github.com/bpx03/QEngine/pull/76)), Muse Glimmer 1.5 on three cards where one link is slow
  ([#199](https://github.com/bpx03/QEngine/pull/199), [#203](https://github.com/bpx03/QEngine/pull/203)), and many proposals and bug reports, from thinking budgets
  ([#4](https://github.com/bpx03/QEngine/issues/4)) to corrupted long prompts
  ([#60](https://github.com/bpx03/QEngine/issues/60))
- [jorgermp](https://github.com/jorgermp): GLM-5.3-Flash on four cards
  ([#43](https://github.com/bpx03/QEngine/pull/43)), the reports behind three fixes
  ([#3](https://github.com/bpx03/QEngine/issues/3), [#21](https://github.com/bpx03/QEngine/issues/21),
  [#44](https://github.com/bpx03/QEngine/issues/44)), and numbers from four cards that made Mistral 5 Nano choose the faster way for prompts ([#188](https://github.com/bpx03/QEngine/issues/188))
- [Hazelhof](https://github.com/Hazelhof): DeepSeek's context in 3.6x less memory
  ([#194](https://github.com/bpx03/QEngine/pull/194)), the draft limit of Flash-Next made visible ([#166](https://github.com/bpx03/QEngine/pull/166)), and more than twenty
  reports measured on up to four RTX 5080, from a crash at load ([#11](https://github.com/bpx03/QEngine/issues/11)) to large images on 16 GB
  cards ([#190](https://github.com/bpx03/QEngine/issues/190)) and Muse Glimmer 1.5 on RTX 5080 ([#196](https://github.com/bpx03/QEngine/issues/196)); also tests of other people's pull requests, which found two
  mistakes in DeepSeek on two cards ([#172](https://github.com/bpx03/QEngine/pull/172), [#174](https://github.com/bpx03/QEngine/pull/174))
- [Berberian007](https://github.com/Berberian007): more W4A16 exports in the Flash-Next converter
  ([#23](https://github.com/bpx03/QEngine/pull/23)), and the report that NVLink bridges stayed unused
  ([club-3090 #2000](https://github.com/noonghunna/club-3090/issues/2000))
- [aarisr](https://github.com/aarisr): a fix in the NaN diagnostics
  ([#45](https://github.com/bpx03/QEngine/pull/45)), and four bug reports
  ([#40](https://github.com/bpx03/QEngine/issues/40), [#41](https://github.com/bpx03/QEngine/issues/41),
  [#47](https://github.com/bpx03/QEngine/issues/47), [#175](https://github.com/bpx03/QEngine/issues/175)), and the crash of a
  pipeline whose K/V pool fills up, cause included ([#214](https://github.com/bpx03/QEngine/pull/214))
- [pewu78](https://github.com/pewu78): formulas in the Windows panel's chat ([#221](https://github.com/bpx03/QEngine/pull/221)), and a chat
  that can be scrolled while a reply is written ([#223](https://github.com/bpx03/QEngine/pull/223)); before that seven bugs in the panel and
  the launcher, from [#112](https://github.com/bpx03/QEngine/issues/112) to [#134](https://github.com/bpx03/QEngine/issues/134),
  cards of unequal size that waited for each other for ever ([#201](https://github.com/bpx03/QEngine/issues/201)), and the short context
  of Mistral 5 Nano on two small cards ([#222](https://github.com/bpx03/QEngine/issues/222))
- [liqlos](https://github.com/liqlos): lookup drafts on pipeline stages
  ([#124](https://github.com/bpx03/QEngine/pull/124)), the proposal behind drafts from earlier replies, now on by default ([#125](https://github.com/bpx03/QEngine/pull/125)),
  and the idea of smaller expert kernels for several conversations on Qwen4-35B-A3B ([#226](https://github.com/bpx03/QEngine/issues/226))
- [zhanmu-tw](https://github.com/zhanmu-tw): dashboard statistics that can be selected and copied
  ([#143](https://github.com/bpx03/QEngine/pull/143))
- [wannagoxuf](https://github.com/wannagoxuf): DeepSeek-V4.1-Flash on two cards ([#172](https://github.com/bpx03/QEngine/pull/172),
  [#174](https://github.com/bpx03/QEngine/pull/174)) and with a smaller drafter ([#173](https://github.com/bpx03/QEngine/pull/173)), and before that on four, before the engine could do it
  ([#147](https://github.com/bpx03/QEngine/pull/147)); and a first version of its image input, whose way into the engine mine follows ([#176](https://github.com/bpx03/QEngine/pull/176))
- [auggiesoft](https://github.com/auggiesoft): long conversations that stay in the archive beside many short requests
  ([#167](https://github.com/bpx03/QEngine/pull/167), [#183](https://github.com/bpx03/QEngine/pull/183)), and experts of Mistral 5 Nano that
  change places with the text on two cards ([#216](https://github.com/bpx03/QEngine/pull/216))
- [ben0112](https://github.com/ben0112): DeepSeek's processor code for Xeons from Skylake-SP to Cooper Lake
  ([#168](https://github.com/bpx03/QEngine/pull/168)), and the first runs of DeepSeek-V4.1-Flash on four real cards
  ([#170](https://github.com/bpx03/QEngine/discussions/170))
- [s1arsky](https://github.com/s1arsky): small screenshots enlarged before the model reads them
  ([#144](https://github.com/bpx03/QEngine/pull/144))
- [tvhdc](https://github.com/tvhdc): expert groups that the other cards map only when they read them, and memory of a card's own where
  the shared part runs out ([#97](https://github.com/bpx03/QEngine/pull/97)), after finding what keeps four RTX 3080 with 20 GB from starting
  ([#9](https://github.com/bpx03/QEngine/issues/9), [#191](https://github.com/bpx03/QEngine/issues/191)), and why a steering vector was slow
  without P2P ([#193](https://github.com/bpx03/QEngine/issues/193))
- [hshamilt](https://github.com/hshamilt): a larger K/V pool on one big card ([#146](https://github.com/bpx03/QEngine/pull/146)), and a crash
  with host timing switched on ([#145](https://github.com/bpx03/QEngine/issues/145))
- [lij768423-svg](https://github.com/lij768423-svg): Muse Glimmer 1.5 that keeps several long documents side by side
  ([#205](https://github.com/bpx03/QEngine/issues/205)), and a drafter that knows the last rows of a reply
  ([#204](https://github.com/bpx03/QEngine/pull/204))
- [masterjuggler](https://github.com/masterjuggler): broken tool calls of Mistral 5 Nano that reach the client as calls again
  ([#215](https://github.com/bpx03/QEngine/pull/215)), the values of a second in the dashboard's chart
  ([#217](https://github.com/bpx03/QEngine/pull/217)), and messages behind an old image that no longer wait for another conversation's
  long prompt ([#225](https://github.com/bpx03/QEngine/pull/225))
- [NightKnight64](https://github.com/NightKnight64): Mistral 5 Nano on one card on Windows
  ([#220](https://github.com/bpx03/QEngine/pull/220))

**Reports, ideas and tests**

- [paulp83](https://github.com/paulp83): the first runs on RTX 5090, which brought the RTX 4090 and 5090 code into the
  Docker images ([club-3090 #1826](https://github.com/noonghunna/club-3090/issues/1826))
- [eddietheengineer](https://github.com/eddietheengineer): faults on long prompts with two cards
  ([#2](https://github.com/bpx03/QEngine/issues/2), [#62](https://github.com/bpx03/QEngine/issues/62)); the script from
  the first report became one of my tests
- [henrykrinkle01](https://github.com/henrykrinkle01): slow links and empty settings
  ([club-3090 #1841](https://github.com/noonghunna/club-3090/discussions/1841)), weight files that pushed the n-gram
  table out of RAM ([#6](https://github.com/bpx03/QEngine/issues/6)), and wrong rows in a pool above 32 GiB, cause included
  ([#195](https://github.com/bpx03/QEngine/issues/195))
- [scrugo-labs](https://github.com/scrugo-labs): replies that stopped at a quoted template marker
  ([#7](https://github.com/bpx03/QEngine/issues/7))
- [cristianflorett](https://github.com/cristianflorett): slow decode through host memory
  ([#20](https://github.com/bpx03/QEngine/issues/20)), arrays too small for six cards
  ([#157](https://github.com/bpx03/QEngine/issues/157)), and the idea of DeepSeek's packed context ([#151](https://github.com/bpx03/QEngine/issues/151))
- [chimpera](https://github.com/chimpera): memory placement on boards that do not report their NUMA nodes
  ([#16](https://github.com/bpx03/QEngine/pull/16))
- [FurudeErika](https://github.com/FurudeErika): measurements on two cards that made the start-up log clearer
  ([#22](https://github.com/bpx03/QEngine/issues/22))
- [dgaglioni](https://github.com/dgaglioni): aborts in long agent runs without P2P
  ([#25](https://github.com/bpx03/QEngine/issues/25)), and the idea of preparing a long prompt in a thread of its own ([#186](https://github.com/bpx03/QEngine/pull/186))
- [gbinka](https://github.com/gbinka): the cause of those aborts ([#34](https://github.com/bpx03/QEngine/pull/34))
- [long4994](https://github.com/long4994): the request for DeepSeek-V4.1-Flash on two cards ([#38](https://github.com/bpx03/QEngine/issues/38))
- [pancakeseo](https://github.com/pancakeseo): restore points for agents that change the end of a prompt
  ([#48](https://github.com/bpx03/QEngine/issues/48))
- [andrew-d](https://github.com/andrew-d): garbled parallel replies with the bf16 cache, cause included
  ([#49](https://github.com/bpx03/QEngine/issues/49))
- [turnavies](https://github.com/turnavies): a transfer path that changed the output of long prompts, and how to fix it
  ([#50](https://github.com/bpx03/QEngine/issues/50), [#51](https://github.com/bpx03/QEngine/pull/51)),
  and the request for `logprobs` on Inkling-2-Mini ([#52](https://github.com/bpx03/QEngine/issues/52))
- [fricwalter](https://github.com/fricwalter): the cause of the start-up fault under WSL2, found independently, and the test of the fix
  ([#69](https://github.com/bpx03/QEngine/issues/69))
- [MistyMoonR](https://github.com/MistyMoonR): three bugs with `--replicas`
  ([#71](https://github.com/bpx03/QEngine/issues/71), [#72](https://github.com/bpx03/QEngine/issues/72),
  [#127](https://github.com/bpx03/QEngine/issues/127)) and the first numbers from RTX 4090 cards
  ([#103](https://github.com/bpx03/QEngine/discussions/103))
- [mdxl](https://github.com/mdxl): a crash behind an old test switch
  ([#74](https://github.com/bpx03/QEngine/issues/74))
- [spirkaa](https://github.com/spirkaa): the request for speed and draft counters in every reply
  ([#82](https://github.com/bpx03/QEngine/issues/82))
- [NasonZ](https://github.com/NasonZ): the request for a way to convert fine-tunes
  ([#85](https://github.com/bpx03/QEngine/issues/85))
- [rboliver70](https://github.com/rboliver70): a hang on two cards without P2P, and the request behind `logit_bias`
  ([#93](https://github.com/bpx03/QEngine/issues/93))
- [phuongncn](https://github.com/phuongncn): the request for a 4-bit KV cache on Qwen4-35B-A3B
  ([#95](https://github.com/bpx03/QEngine/issues/95))
- [neilitalia](https://github.com/neilitalia): a hand-made conversion that kept every untouched weight, as the converter
  does now ([#98](https://github.com/bpx03/QEngine/issues/98))
- [JanTren](https://github.com/JanTren): tool arguments written as Python's `True` and `False`
  ([#100](https://github.com/bpx03/QEngine/issues/100))
- [3dh-de](https://github.com/3dh-de): broken and cut tool calls
  ([#160](https://github.com/bpx03/QEngine/issues/160)), and the request for a token ban for the whole server
  ([#162](https://github.com/bpx03/QEngine/issues/162))
- [q8atnight](https://github.com/q8atnight): why long prompts were slow with the KV cache in host RAM, and the setting that
  fixes it ([#198](https://github.com/bpx03/QEngine/issues/198))
- [Vicovac](https://github.com/Vicovac): Mistral 5 Nano on one card with a desktop processor, where it was too slow
  ([#164](https://github.com/bpx03/QEngine/discussions/164))
- [ppgsew](https://github.com/ppgsew): the first numbers of Muse Glimmer 1.5 on an RTX 4090, and a steering vector that was
  loaded twice ([#200](https://github.com/bpx03/QEngine/issues/200)), and the question about the date at midnight, which turned up a fault in
  gpt-oss-120B ([#227](https://github.com/bpx03/QEngine/issues/227))
- [adamjen](https://github.com/adamjen): the converter for compressed-tensors exports of Qwen4-35B-A3B, asked for with a way to do it
  ([#208](https://github.com/bpx03/QEngine/issues/208))
- [lbgos](https://github.com/lbgos): why broken tool calls of Mistral 5 Nano came as text, cause included
  ([#211](https://github.com/bpx03/QEngine/issues/211))
- [pajitosingh](https://github.com/pajitosingh): tool calls of Muse Glimmer 1.5 with a parameter too many, with a way to read them
  ([#228](https://github.com/bpx03/QEngine/issues/228))

And thank you, [club-3090](https://github.com/noonghunna/club-3090)! Around noonghunna's project a great community has
grown, on GitHub and on Discord. Its members run QEngine on hardware I do not own and write down what they find, and
the project's benchmark and quality tests are part of my own release tests.

If your work is in the engine and your name is missing here, please open an
[issue](https://github.com/bpx03/QEngine/issues).
