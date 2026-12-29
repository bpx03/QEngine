# Setup, question by question

Back to the [README](../README.md).

`./start.sh` sets up a model and starts it. This page explains every question in the order in which it comes: what it is, what it changes, what it costs and what to choose. You can also just press Enter
every time; the recommended answers fit your computer.

- [How to answer](#how-to-answer)
- [The questions](#the-questions): [model](#which-model), [version](#which-version-of-the-model), [folder](#where-is-the-model-or-where-should-it-go), [recommended settings](#use-the-recommended-settings),
  [exactness](#fast-or-exactly-as-published), [cards](#which-cards), [desktop](#how-much-memory-should-stay-free), [stored conversations](#how-exactly-should-conversations-be-stored), [context](#how-long-may-one-conversation-get),
  [RAM or cards](#where-should-conversations-be-kept), [room for all](#how-much-memory-for-all-conversations-together), [sharing the work](#how-should-the-cards-share-the-work), [at once](#how-many-conversations-at-once),
  [idle](#how-much-ram-for-idle-conversations), [disk](#keep-conversations-on-disk), [long prompts](#read-very-long-prompts-faster), [images](#should-the-model-see-images), [steering vector](#use-a-steering-vector),
  [thinking](#how-long-should-the-model-think), [network and port](#who-may-use-it-and-which-port)
- [What happens after the questions](#what-happens-after-the-questions)
- [Examples](#examples): [a real one, three cards](#a-real-one-three-cards), [one card](#one-card-with-24-gb), [1M context on three cards](#three-cards-and-1m-tokens-of-context), [an agent with helpers](#an-agent-with-several-helpers), [without questions](#without-questions),
  [llama-swap](#llama-swap)
- [When a start fails](#when-a-start-fails), [what a start really took](#the-file-of-the-last-start), [share it](#share-what-your-computer-really-took)
- [Change settings later, update, remove](#change-settings-later)

The screens on this page are the setup's own text. **All but [one](#a-real-one-three-cards) are for made-up computers,** with one to three RTX 3090, so that every question has an example; the amounts in them are calculated.

<a id="estimates"></a>**The amounts are estimates.** The setup calculates them for your cards before anything is loaded. I check the calculation against real starts on my computer, with one to three RTX 3090, and against results that
users send ([the list](results.md)). The summary says how many starts of that model on such cards it was checked against. For other cards it can be off. The engine measures the exact values when it starts, and the setup tells you if they are
clearly different.

## How to answer

```text
Type the number or letter of an answer. Enter takes the marked one (>). b goes
back, q quits.
```

- `b` goes back one question, as often as you like.
- Where a number is asked, you can type your own: `800K` or `2.5M` for tokens, `20GB` for memory. For tokens, 1K is 1,024 and 1M is 1,048,576, as usual with computers, so 1M on the screen is 1,048,576 in a log. `262K` and `256K` mean the same: 262,144 tokens.
- Where the prompt says `? = explain`, `?` prints a longer explanation.
- The very first start puts Python packages for the server into the QEngine folder (about 100 MB). After that nothing is downloaded, built or installed before you have said yes. You can stop at any time with `q` or
  Ctrl+C. A download goes on where it was.

First it shows your computer: the cards and how much of their memory is in use, RAM, free disk space, the driver, the PCIe slots, and whether the cards can exchange data directly
([P2P](hardware.md#with-and-without-gpu-p2p)). If a card shows several GB in use, another program holds them; end it before you start a model.

**Words that come up often:**

- **Token:** models read and write text in tokens. One is about three quarters of an English word, so 262K tokens are about 600 pages.
- **Experts:** some models are made of many small parts, called experts, and use only a few of them for each token. The others can wait in RAM.
- **K/V cache:** the model's notes about your conversation, so that it does not read it again for every word.
- **Distance (KLD):** how much the predictions change against a more exact version of the model. 0 is no change.
- **Drafts:** tokens that a small helper guesses ahead. The model checks them, so the text stays its own and comes faster.

## The questions

The first four come every time. The others come only when you choose everything yourself, and only those that your model and your cards have a choice for.

### Which model?

```text
Which model?
  Only models that fit this computer can be chosen.
  Not on this computer: Qwen3.8-Flash-Next (needs 2 cards), gpt-oss-120B (needs
  3 cards), GLM-5.3-Flash (needs 3 cards), DeepSeek-V4.1-Flash (needs 2 cards)
  > 1. Qwen4-35B-A3B      46.2 GB  all-round model, runs on almost any card
                          recommended
    2. Muse Glimmer 1.5   17.8 GB  Meta's 30B model; reads images and videos
    3. Mistral 5 Nano     63.3 GB  95B mixture-of-experts model
    4. Qwen3.8-27B        19.5 GB  dense 27B model, strong for its size
    5. Inkling-2-Mini     21.5 GB  small mixture-of-experts model, RTX 3000
                          cards only
    or type the name of another one, to try it anyway
  Choice [Enter = 1]:
```

The size is the download. The list holds only what fits your computer, and the line above it says what the others lack. By my estimate they do not run; you can type a name and try anyway.

**What to choose:** the recommended one, if you have no favourite. [Which model for my cards](../README.md#supported-models) has speeds and requirements side by side, and each model has a page of its own.

### Which version of the model?

Only for Qwen4-35B-A3B and Qwen3.8-27B. The versions differ in how exactly the numbers of the model are stored.

```text
  > 1. 4-bit                  46 GB; distance to the original 0.072 (KLD)
                              recommended
    2. 6-bit                  54 GB, needs 2 cards; distance 0.041: nearest to
                              the original, a little slower; 4.0 GB more on
                              each card; room for 74K tokens more (8-bit)
    3. 4-bit, first version   46 GB; distance 0.088
    4. 4-bit everywhere       44 GB; distance 0.131, a little faster
```

The distance says how much the predictions differ from the original model; 0 would be the same model. **It costs** card memory: the experts of the 6-bit version take 1.5 times the room, the 8-bit
version of Qwen3.8-27B takes 12.8 GB more over all cards. **What to choose:** the recommended one. Take the larger one when you have the cards and care about exactness more than speed.

### Where is the model, or where should it go?

```text
  If you already have it, type the path of its folder.
  > 1. models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
    or type the path of another folder
```

Enter puts it into the `models` folder of QEngine. Type a path if it should go to another drive, or if you have the model already: the setup looks at the files and downloads only what is missing. It checks
the free space first. Then it asks **"Download the model?"** with the size.

### Use the recommended settings?

```text
Use the recommended settings for this computer?
  > y = 1 card, context 262K, up to 4 conversations at once, images off,
        thinking high
    n = choose everything myself
  Choice [Y/n]:
```

**What to choose:** `y` for a start. You can change everything later. With `n` the questions below follow. If you want images, a longer context or more helpers at once, take `n`.

The recommendation is made for one person with a coding agent: 4 conversations at once and 262K tokens of context, or the longest that fits your cards.

### Fast or exactly as published?

Mistral 5 Nano and Inkling-2-Mini. The fast form rounds some of the weights a little.

```text
  > 1. fast           distance to the published weights 0.0056 (KLD)
                      recommended
    2. as published   distance 0.0052; slower, most of all with long prompts;
                      0.3 GB more on each card; room for 166K tokens less (FP8)
```

**It costs** 0.3 GB of each card, and so room for conversations: on Mistral 5 Nano with three cards 166K tokens, on Inkling-2-Mini with one card 16K (both in 8 bits). **What to choose:** fast. The
difference between the two is small. Option: `--weights original`.

### Which cards?

```text
Which cards?
  More cards are faster. Cards you leave out stay free for other programs.
  > 1. 3 cards (0, 1, 2)   one conversation up to 262K; room for 1.1M tokens
                           (FP8)  recommended
    2. 2 cards (0, 1)      one conversation up to 262K; room for 1.83M tokens
                           (FP8); 13 GB of the experts in RAM; the screen's
                           card stays free
    3. 1 card (0)          one conversation up to 262K; room for 740K tokens
                           (FP8); 51 GB of the experts in RAM; the screen's
                           card stays free
    or type the numbers of the cards, e.g. 0,2 (one card alone with a comma: 2,)
```

The numbers are those of `nvidia-smi`. **It costs** nothing beyond the memory of the cards you give. With fewer cards, large models keep a part of themselves in RAM: Mistral 5 Nano 13 to 16 GB with two cards,
38 GB with one, or 51 when the RAM is large enough to hold them all. **What to choose:** all of them, unless you want to play or render on one meanwhile. Option: `--cards 0,2`.

### How much memory should stay free?

Only when one of the cards draws your screen.

```text
How much memory should stay free on the card that draws your screen?
  Too little makes the desktop stutter. A browser with many tabs or a second
  monitor needs more.
  One GB more there: room for 437K tokens less (FP8).
  > 1. 1.5 GB   a normal desktop  recommended
    2. 3 GB     browser with video, games in the background; room for 682K
                tokens less (FP8)
    or type any amount in GB, e.g. 2.5
```

**It costs** exactly that memory of the card, and sometimes more: where every card holds the same share, the fullest one decides for all. Mistral 5 Nano on three cards loses room for 437K tokens (in 8 bits) with the first GB more
that stays free on one of them. **What to choose:** 1.5 GB. Take more when the desktop stutters. Option: `--free-vram 1.5`, or one value per card: `--free-vram 0.8,0.8,1.5`.

### How many processor threads may the model use?

Only for models that do not fit completely on the cards and let the processor compute the rest: Mistral 5 Nano on one card, GLM-5.3-Flash and DeepSeek-V4.1-Flash.

```text
How many processor threads may the model use?
  The model does not fit completely on your card. A part of it stays in RAM,
  and the processor helps to compute it. Type how many of its 48 threads it
  may use. Take fewer when other programs need the processor, or when answers
  are slower than you expect: more is not always faster.
  > 1. 16   this computer has 48  recommended
    2. 8    other programs keep more of the processor
    or type any number up to 16
```

**It costs** no memory. **What to choose:** the recommended number. Take fewer when you work on the same computer and it feels slow. Option: `--cpu-threads 8`.

### How exactly should conversations be stored?

The model keeps notes about everything it has read, so that it does not read it again for each new word. This is the K/V cache, and it can be stored more or less exactly. Every model has the choice since 2.7.3. On Mistral 5 Nano with three cards:

```text
  > 1. FP8      Mistral publishes the model with exactly this format, so
                nothing is lost; room for 1.1M tokens; 2.0 KB per token on each
                card (FP8)  recommended
    2. 4-bit    a little less exact: distance to the published model 0.0086
                instead of 0.0056 (KLD); room for 776K tokens more; writes as
                fast; reads about 9 % faster; 1.2 KB per token on each card
                (4-bit), 1.6 times less
    3. 16-bit   not more exact: the published model rounds to 8 bits itself;
                room for 544K tokens less; writes and reads as fast; 3.5 KB per
                token on each card (16-bit)
```

**What to choose:** the usual format, which is marked. Take fewer bits when a conversation should get longer than fits, or when several long ones should stay ready. The setup says why your model has its usual format and what the others cost.

The distance (KLD) says how much the predictions change. Two exact computations also differ a little; a distance of about that size is no loss that anybody can measure. All models side by side: [K/V cache](kv-cache.md#format). The speeds are in
percent because your computer is faster or slower than mine. They are a guide, not a promise: [K/V formats in numbers](kv-speeds.md). Option: `--kv-bits 4`.

### How long may one conversation get?

This is the context: everything the model sees at once, your messages, its replies, files and tool results. When it is full, the oldest part has to be dropped or summed up.

```text
How long may one conversation get (context)?
  262K tokens are about 600 pages. Most people never need more; coding agents
  like 262K.
    1. 131K   fits; a full conversation takes 0.3 GB on each card (FP8); room
              for 8 of them
  > 2. 262K   fits; a full conversation takes 0.5 GB on each card (FP8); room
              for 4 of them  recommended
    3. 524K   fits; a full conversation takes 1.0 GB on each card (FP8); room
              for 2 of them; writing gets slower as it grows
    4. 1M     fits with conversations in RAM (next question); a full
              conversation takes 5.0 GB of RAM (FP8) and 0.4 GB on each card;
              room for 3 of them; writing gets slower as it grows
    or type any length, e.g. 200K, 800K or 1M
```

**It costs** memory only for what a conversation really holds. A higher limit costs little while your chats are short. On Qwen4-35B-A3B with one card and on Qwen3.8-Flash-Next room for one full conversation is kept from the start, and parts
of the model move to RAM for it.

**An example.** Each token takes a fixed number of bytes. On Muse Glimmer 1.5 with one card it is 4,256. A full conversation of 262,144 tokens therefore takes 262,144 × 4,256 bytes = 1.1 GB. On
Qwen3.8-27B with two cards, stored in 8 bits, it is 17,408 bytes on each: 4.6 GB of each card. The number for every model is in [What each option costs](advanced.md#what-each-option-costs).

**What to choose:** 262K. Take 1M for whole code bases or many documents in one conversation. The two Qwen3.8 models were trained for 262K; more is possible but [less reliable](advanced.md#context-up-to-1m-tokens-yarn-opt-in).
Option: `--max-ctx 1M`.

### Where should conversations be kept?

Mistral 5 Nano and Qwen3.8-Flash-Next.

```text
Where should conversations be kept?
  The cards' memory is fastest but small. RAM holds millions of tokens; writing
  gets a little slower.
    1. on the cards   about 1.04M tokens take 2.2 GB on each card (FP8); only
                      as long as the desktop takes no more memory than now
  > 2. in RAM         about 3.16M tokens take 16 GB of RAM (FP8) and 1.4 GB on
                      each card; you choose how much  recommended
```

**It costs** RAM: 1M tokens take 5.0 GB on Mistral 5 Nano (in 8 bits) and 14.2 GB on Qwen3.8-Flash-Next (in 8 bits), and an index takes a little of the cards. Writing is 3 to 5 % slower on Mistral with three cards. **What to choose:** the marked answer. The setup marks RAM when the context you asked for does not
fit on the cards, or only just fits. The other models keep conversations on the cards, and the setup says why ([the reason in numbers](kv-cache.md#place)). Option: `--kv-place ram`.

### How much memory for all conversations together?

This is not the length of one conversation, but the room they all share. A conversation takes only what it uses: ten chats of 20K tokens take 200K.

```text
  > 1. 3.16M   16 GB of RAM (FP8) and 1.4 GB on each card: 3 conversations of
               1M; what the engine takes by itself  recommended
    2. 1M      4.7 GB of RAM (FP8) and 0.4 GB on each card: 1 conversation of
               960K; one conversation gets 960K at most (FP8)
    3. 2M      9.7 GB of RAM (FP8) and 0.8 GB on each card: 1 conversation of
               1M
    4. 4M      20 GB of RAM (FP8) and 1.7 GB on each card: 3 conversations of
               1M
    or type any amount: tokens (2.5M, 6M) or RAM (20GB)
```

When the room is full, the conversation that waited longest moves to the RAM for waiting ones. It comes back when you write there again. **What to choose:**

| You are | Room to choose |
|---|---|
| one person with one chat | the size of one context |
| one person with a coding agent and helpers (3 to 5 long conversations) | about 1M |
| several people or many agents | 3M to 4M |

On the cards, the engine takes all that is free by default; take less when other programs need the memory. On Mistral 5 Nano with one card the index of a larger room takes the place of experts, so it writes more slowly. Option: `--kv-pool 3M` or
`--kv-pool 20GB`.

### How should the cards share the work?

Qwen4-35B-A3B and Qwen3.8-Flash-Next with two cards or more. The other models work in one way only.

```text
  > 1. automatic                  the engine picks what suits your cards and
                                  settings  recommended
    2. side by side (tp)          every card computes a part of each layer;
                                  best for one chat; room for 702K tokens more
                                  (8-bit)
    3. one after the other (pp)   every card has its own layers; for long
                                  prompts, many chats, slow slots or cards of
                                  different size; room for 702K tokens more
                                  (8-bit)
    4. separate copies            one complete engine on each card; for many
                                  short chats; room for 12K tokens more
                                  (8-bit); 5.0 GB more of the experts in RAM
```

With three cards Qwen4 also offers "2 + 1": two cards as one engine, the third as a second one. **It costs** no extra RAM except for separate copies: each keeps the whole model on its card, so less room is left for conversations. **What to
choose:** automatic. If you are alone on three cards with Qwen4, take "side by side": one conversation is then about a fifth faster. Option: `--split tp`.

### How many conversations at once?

```text
How many conversations at once, at most?
  More than that wait in a queue. Together they write more in total, but each
  one more slowly.
    1    only you, one chat
  > 4    you, also with a coding agent  recommended
    8    an agent with several helpers at once
    16   several agents or people
    32   many at once
    or type any number up to 32
  Number [Enter = 4]:
```

Here you type the number itself, not the place in the list. A coding agent often starts helpers, and each one is a conversation.

**Why 4 is recommended:** it is enough for one person with a coding agent, and room that is kept for more would be taken from the model or from the context. On Inkling-2-Mini with two cards one conversation can have 980K tokens with 4 at once and 857K
with 8 (in 8 bits). Only the setup recommends 4; a start by hand without `--max-seqs` takes the model's own number, 8 to 32.

**It costs** card memory on some models: Qwen3.8-Flash-Next on three cards keeps 11.0 GB of its experts in RAM with
4 and 16.8 GB with 32; Qwen4-35B-A3B on one card 3.9 and 6.3 GB (calculated). On Muse Glimmer 1.5 and Mistral 5 Nano with several cards it costs almost nothing. **What to choose:** 4 for one person, 8 for an agent that works with
many helpers. GLM-5.3-Flash and DeepSeek-V4.1-Flash answer in turns, so more at once is not faster in total. Option: `--max-seqs 8`.

### How much RAM for idle conversations?

```text
How much RAM for conversations that are idle?
  They leave the cards and come back without being read again, which saves long
  waits. One of 100K tokens takes 0.8 GB (FP8).
  > 1. 93 GB   about 116 conversations of 100K tokens  recommended for this
               computer
    2. 46 GB   about 57 conversations of 100K tokens
    3. none    a conversation that had to leave is read again from the start
    or type any amount in GB, e.g. 40GB
```

**It costs** what you allow, and only while conversations wait. The memory is given back when the computer runs short. **What to choose:** the recommended amount; less when other programs need the RAM. Option: `--idle-ram 40`. `--free-ram 16` is the other side of it: so much RAM stays free for other programs.

### Keep conversations on disk?

The three Qwen models. After a restart, a long conversation then goes on without being read again. **It costs** up to 200 GB of disk space, no card memory, and **it wears out your SSD**: each save writes the whole conversation again, 2 to 4 GB for 100K tokens,
and a busy day has many saves. On Qwen3.8-Flash-Next it is experimental. **What to choose:** no. Conversations wait in RAM anyway, without any wear. Say yes only if you restart the server often, and then best on a drive that you can spare. Option: `--disk-cache kv-cache` (a folder; this one lies in the QEngine folder).

### Read very long prompts faster?

Qwen3.8-27B with a context of 524K or more. The model then skips parts of the text that hardly matter for the next word: a prompt of 524,288 tokens takes 103 to 114 seconds instead of 225 on three RTX 3090. **It costs** exactness, about 0.5 GB on each
card, and it needs P2P. **What to choose:** no, unless you work with such documents all the time. Option: `--sparse-prompts 1`.

### Should the model see images?

```text
Should the model see images?
  You can then send screenshots and photos. Needs PyTorch: one more download of
  several GB, once.
  > 1. no    text only  recommended
    2. yes   3.3 GB of RAM; card memory only while an image is read
```

Muse Glimmer 1.5 reads images and videos by default and needs no PyTorch. gpt-oss-120B, Inkling-2-Mini and GLM-5.3-Flash read text only. **It costs** 1.4 GB of one card on Qwen3.8-27B, about 0.7 GB on Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash; on
the others card memory only while an image is read, and 0.9 to 3.3 GB of RAM. DeepSeek needs one more download of 0.97 GB. **What to choose:** yes, if you want to send screenshots. Option: `--vision 1`.

### Use a steering vector?

A small file that shifts how the model behaves while it writes. Qwen3.8-Flash-Next comes with one that makes the model refuse fewer requests, for Mistral 5 Nano there is one to download (13 KB), and most models take your own `.gguf`
file. **It costs** next to no memory; Mistral writes about 3 % slower with one. The one for fewer refusals removes a safety behaviour, and you are responsible for the output. **What to choose:** no. More: [Activation
steering](advanced.md#activation-steering). Option: `--steer FILE`.

### How long should the model think?

```text
How long should the model think before it answers?
  More thinking gives better answers to hard questions and takes longer. An
  application can still ask for another level.
    1. low    short
  > 2. high   the model's own default
    3. max    longest
```

The levels are those of the model. Mistral 5 Nano, Muse Glimmer 1.5 and gpt-oss-120B always think; the others have "off". **It costs** time and tokens of the conversation, no extra memory. **What to choose:** the default. Take a lower level for quick
answers. Option: `--reasoning-effort low`, `--think 0` for off, `--thinking-budget 4096` for a limit.

### Who may use it, and which port?

```text
Who may use it?
  There is no password. Open it only in a network you trust.
  > 1. this computer only                  recommended
    2. other computers in my network too   for a laptop or phone

Which port?
  The number in the address. Change it only if another program uses it.
  > 1. 8080   recommended
```

Options: `--host 0.0.0.0` and `--port 9000`. If the port is taken when you start, the setup suggests a free one.

## What happens after the questions

1. **The summary:** everything that was chosen, an [estimate](#estimates) of the memory with a table of what lies where, warnings with `!`, and the command that does the same without the setup.
2. **"Save these settings as your default?"** if you changed something. Then every question starts from these answers the next time.
3. **"Build the engine?"** The engine is compiled on your computer, once for each model. That uses all processor cores.
4. **"How should the missing tools be installed?"** if something is missing. NVIDIA's CUDA Toolkit goes into your home folder (`~/.local/share/qengine/cuda-13.1`) without administrator rights, and your driver is not touched: 78 MB to download for Qwen4-35B-A3B,
   Qwen3.8-27B, Qwen3.8-Flash-Next, Muse Glimmer 1.5 and Mistral 5 Nano, 876 MB for the other four. CMake and Ninja go into QEngine's own folder. You can also have the commands shown and do it yourself.
5. **"Install g++ 13, 14 or 15?"** if it is missing. The setup shows the command, for example `sudo apt install g++-14 git`. It runs after the download, and then `sudo` asks for your
   password. This is the only step with administrator rights.
6. The download, the build and the start, one after the other. The questions come before the long work, so you can leave it alone until it asks **"Start the engine?"** (or `sudo` for your
   password).

Then it prints the addresses:

```text
  Ready.

  OpenAI address      http://127.0.0.1:8080/v1
  Anthropic address   http://127.0.0.1:8080
  Model name          muse-glimmer-1.5-30b-qengine
  API key             any text
  Dashboard           http://127.0.0.1:9393

  Try it:
    curl http://127.0.0.1:8080/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model": "muse-glimmer-1.5-30b-qengine",
           "messages": [{"role": "user", "content": "Hello"}]}'
```

It also shows the commands for a chat page in the browser and for Claude Code. If the engine took other values than the estimate, one line says which, and it asks whether you would [share them](#share-what-your-computer-really-took). The engine runs in this terminal: leave it open. Ctrl+C stops it.

## Examples

### A real one: three cards

This one is not made up. It is my own computer: three RTX 3090, 256 GB of RAM, the screen on the second card, and the model already there. The answers were `glimmer` at "Which model?" and Enter for everything else.

```text
Use the recommended settings for this computer?
  > y = 3 cards, context 262K, up to 4 conversations at once, images on,
        thinking xhigh
    n = choose everything myself
  Choice [Y/n]:

===============================================================================
 Muse Glimmer 1.5 on 3 cards
===============================================================================
  Cards                0: RTX 3090 24 GB, 1: RTX 3090 24 GB (screen), 2: RTX
                       3090 24 GB
  Work on the cards    side by side (tp), the only way of this model
  Free for the desktop 1.5 GB on card 1
  One conversation     up to 262K tokens, about 600 pages; a full conversation
                       takes 0.6 GB on 2 of the cards (4 / 8-bit)
  All conversations    about 4.15M tokens (4 / 8-bit) on the cards, at most 4
                       at once
  Stored as            4 / 8-bit: 2.1 KB a token on each card
  Idle conversations   up to 94 GB of RAM, about 157 conversations of 100K
                       tokens
  Images               yes, videos too
  Steering vector      none
  Thinking             xhigh
  Address              http://127.0.0.1:8080/v1 (this computer only)

  Estimate, checked against 2 real starts of this model on 3 x RTX 3090, all
  with settings like these.
  The engine fits the exact values when it starts. 1 GB is 1,000,000,000 bytes,
  so a card sold with 24 GB has 25.8.

  GB                           card 0  card 1  card 2     RAM
  Weights and buffers            15.2    15.3    15.2     3.5
  Conversations (4 / 8-bit)       9.4     0.4     9.4
  Images                                                  1.7
  Engine, together               24.6    15.7    24.6     5.2
  Idle conversations                                     94.4
  Others, driver                  0.5     2.5     0.4
  Free                            0.7     7.6     0.8   170.1

Start the engine?
  > y = start it now
    n = do not start, only show how to start it later (also with llama-swap)
  Choice [Y/n]:

  Ready.  One conversation up to 262K, 4.19M for all together
```

"4 / 8-bit" is what the setup now calls "8 / 4-bit": this run is a little older than the choice of the [format](kv-cache.md#format). The estimate said 4.15M tokens for all conversations, and the engine found room for 4.19M.

What came after the answers, on this computer (a processor with 24 cores):

| Step | Time |
|---|---:|
| building the engine, once | 1 min 42 s |
| the first start, from "start it now" until it was ready | 28 s |
| two later starts, with the model's files still in RAM | 14 s and 11 s |

A start reads the weights from the drive onto the cards ("loading the model"), measures what is free and gives the rest to the conversations ("fitting the memory"), and tries the usual steps once ("warming up"). The weights for images are read after that,
while nobody asks for anything. Larger models take longer: GLM-5.3-Flash, with 157 GB of experts in RAM, needed 1.4 to 3.7 minutes in my runs.

### One card with 24 GB

Made up: a computer with one RTX 3090, 64 GB of RAM and a desktop. Muse Glimmer 1.5, recommended settings:

```text
$ ./start.sh glimmer

===============================================================================
 Muse Glimmer 1.5 on 1 card
===============================================================================
  Model folder         models/Muse-Glimmer-1.5-30B-INT4 (downloaded first, 17.8
                       GB)
  Cards                0: RTX 3090 24 GB (screen)
  Free for the desktop 1.5 GB on card 0
  One conversation     up to 262K tokens, about 600 pages; a full conversation
                       takes 1.1 GB on the card (8 / 4-bit)
  All conversations    about 1.47M tokens (8 / 4-bit) on the cards, at most 4
                       at once
  Stored as            8 / 4-bit: 4.3 KB a token on the card
  Idle conversations   up to 24 GB of RAM, about 40 conversations of 100K
                       tokens
  Images               yes, videos too
  Steering vector      none
  Thinking             xhigh
  Address              http://127.0.0.1:8080/v1 (this computer only)

  Estimate, checked against 4 real starts of this model on one RTX 3090, 2 of
  them with settings like these.
  The engine fits the exact values when it starts. 1 GB is 1,000,000,000 bytes,
  so a card sold with 24 GB has 25.8.

  GB                           card 0     RAM
  Weights and buffers            16.6     3.0
  Conversations (8 / 4-bit)       6.7
  Images                                  1.7
  Engine, together               23.3     4.7
  Idle conversations                     24.0
  Others, driver                  0.9
  Free                            1.6    40.0

  The command for this (you can also run it without the wizard)

    server/run.sh --model models/Muse-Glimmer-1.5-30B-INT4 --free-vram 1.5 \
      --max-seqs 4
```

1.47M tokens for all conversations are about five full ones of 262K. That is enough for a chat and an agent side by side.

### Three cards and 1M tokens of context

Made up: three RTX 3090, 128 GB of RAM, a desktop on the third card. Mistral 5 Nano, "choose everything myself", and these answers; Enter for the rest:

| Question | Answer | Why |
|---|---|---|
| How long may one conversation get? | `1M` | a whole code base in one conversation |
| Where should conversations be kept? | Enter: in RAM | on the cards it would fit only as long as the desktop takes no more memory than now |
| How much memory for all conversations together? | `3M` | three conversations of that length |

```text
  One conversation     up to 1M tokens, about 2400 pages; a full conversation
                       takes 5.0 GB of RAM (FP8) and 0.4 GB on each card
  All conversations    about 2.95M tokens (FP8) in RAM, at most 4 at once

  GB                           card 0  card 1  card 2     RAM
  Weights and buffers             4.2     4.2     4.2     5.5
  Experts                        16.7    16.7    16.7
  Conversations (FP8)             1.4     1.4     1.4    14.7
  Engine, together               22.3    22.3    22.3    20.2
  Idle conversations                                     93.5
  Others, driver                  0.4     0.4     0.9
  Free                            3.1     3.1     2.6    21.0

  ! The index of so many tokens also takes 1.3 GB of each card.
  ! The conversations go to RAM: on the cards it would fit only as long as the
    desktop takes no more memory than now.

  The command for this (you can also run it without the wizard)

    server/run.sh --model models/Mistral-5-Nano --free-vram 0.8,0.8,1.5 \
      --max-ctx 1M --kv-place ram --kv-pool 3M --max-seqs 4
```

### An agent with several helpers

Made up: two RTX 3090 without P2P, 64 GB of RAM. A coding agent that starts up to seven helpers. Qwen4-35B-A3B, "choose everything myself":

| Question | Answer | Why |
|---|---|---|
| How many conversations at once? | `8` | the agent and seven helpers |

```text
  One conversation     up to 262K tokens, about 600 pages; a full conversation
                       takes 1.6 GB on each card (8-bit)
  All conversations    about 500K tokens (8-bit) on the cards, at most 8 at
                       once
  Idle conversations   up to 20 GB of RAM, about 10 conversations of 100K tokens

    server/run.sh --model models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
      --free-vram 0.25,1.5 --max-seqs 8
```

Eight conversations share 500K tokens here. Helpers are usually short, so that is enough. If all of them get long, there are two ways to more room: `--kv-bits 4` (1.7 times the tokens), or `--split tp`, which gives the
memory for reading long prompts to the conversations.

### Without questions

```bash
./start.sh glimmer --yes                              # recommended settings, or your saved default
./start.sh mistral5 --max-ctx 1M --kv-place ram --yes # with options
./start.sh --last                                     # as the last time
./start.sh glimmer --max-ctx 1M --dry-run             # only prints the command
./start.sh --help                                     # all options
```

`--yes` also downloads and builds what is missing. It never installs anything with administrator rights: when g++ is missing it prints the command and ends. The names are `qwen4`, `glimmer`, `mistral5`,
`qwen3.8-27b`, `flash-next`, `gpt-oss`, `inkling`, `glm` and `deepseek`. An option that your model cannot follow gets one line with the reason, and the start goes on:

```text
  --kv-place has no effect on Muse Glimmer 1.5: it reads the whole conversation
  for every word, which would be several times slower from RAM. Idle
  conversations wait in RAM anyway (--idle-ram)
```

All options: [Common options](advanced.md#common-options).

### llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) starts the model that an application asks for and stops the one before. At the end the setup prints an entry for its `config.yaml`, with full paths:

```yaml
healthCheckTimeout: 900   # once, at the top: large models load slowly
models:
  muse-glimmer-1.5-30b-qengine:
    cmd: >-
      /path/to/QEngine/server/run.sh --port ${PORT}
      --model /path/to/QEngine/models/Muse-Glimmer-1.5-30B-INT4
      --free-vram 1.5 --max-seqs 4
    checkEndpoint: /health
```

Set up each model once with `./start.sh NAME`. Answer "n" to "Start the engine?", because llama-swap starts it with the first request. More: [Clients](clients.md#behind-llama-swap-or-another-model-switcher).

## When a start fails

The setup prints the engine's reason and what to change:

```text
  The engine did not start.

    Not enough memory on card 0: 21.0 GB are needed, 3.1 GB are free

  What to change: Give it less to hold: a shorter context (--max-ctx 128K),
  fewer conversations at once (--max-seqs 4). End other programs that use the
  cards; nvidia-smi lists them.
```

| What you see | What to do |
|---|---|
| Not enough memory on a card | `nvidia-smi` lists the programs that hold it. End them, or choose fewer cards, a shorter context or fewer conversations |
| "Missing: NVIDIA driver 590 or newer" | install the [driver](https://www.nvidia.com/en-us/drivers/) and restart the computer. The setup never touches it |
| "Missing: g++ 13, 14 or 15" without a command | your system has no fitting compiler (Arch, Debian 12). Use [Docker](docker.md) |
| "The build failed" | the reason stands above that line. A full disk and too little RAM are the usual ones |
| The download stops | run `./start.sh` again; it goes on where it was |
| Another program uses the port | the setup suggests another one, or `--port 8090` |

**Not clear?** This prints what an issue needs:

```bash
./start.sh --report
```

It shows your cards, the PCIe slots, the links between the cards with their measured speed, processor, RAM, system and tools, and then the file of the last start. It contains no names of you or the computer, no serial numbers and no folders. Paste it into an
[issue](https://github.com/bpx03/QEngine/issues). To measure the links it copies small blocks between the cards, so run it when no model is busy.

### The file of the last start

Every start writes `~/.cache/qengine/last-start.md`, also one with Docker, llama-swap or by hand. It lists each setting with its value, **who chose it** (you, the setup or the engine) **and why**, what the engine really took, and every
warning. An excerpt:

```text
| Setting | Option | Value | Chosen by | Why |
|---|---|---|---|---|
| Card memory left free (GB) | `--free-vram` | 1.5 | the setup wizard | the card that draws your screen keeps memory for the desktop |
| Longest conversation (tokens) | `--max-ctx` | 262,144 | the engine |  |
| Conversations at once | `--max-seqs` | 4 | the setup wizard | enough for one person with a coding agent; ... |
```

The full log is in `~/.cache/qengine/logs/`.

### Share what your computer really took

The estimates get better with every computer that I know the real values of. I have one, with three RTX 3090. If you would like to add yours, start a model and then run this in a second terminal:

```bash
./start.sh --share
```

It prints a text and the address of a [form](https://github.com/bpx03/QEngine/issues/new?template=results.yml), and you paste the one into the other. **Nothing is sent by itself.** The text has your cards, RAM, processor and driver, the settings, what the engine took and what the setup had
estimated; no names, folders, serial numbers or conversations. It asks whether it may also measure the speed, with a few short requests, and does that only while nobody else uses the server. Results are listed in [Results by model and cards](results.md), with
the number of the issue. The setup asks once for a model, when the values were new or different; `./start.sh --share no` means never.

## Change settings later

Stop the engine first with Ctrl+C in its window: a second one would find the cards full. Then run `./start.sh` again. It first offers the settings of the last time, and one Enter starts with them:

```text
Use the settings from last time?
  > y = Muse Glimmer 1.5, 1 card, context 262K, up to 4 conversations at once,
        images on, thinking xhigh: starts at once
    n = choose again
```

`n` starts from the model again. The model and the engine that are there are not downloaded or built a second time. To change one thing only, name it: `./start.sh glimmer --max-ctx 1M --yes`.

**Update.** Stop the engine, then:

```bash
git pull
./start.sh
```

When the sources are newer than the engine, the setup asks "Build the engine again?". Say yes.

**Another model.** `./start.sh` and `n`, or `./start.sh NAME`. Several models can lie side by side; only one runs at a time on the same cards.

**Remove it.** Delete the `QEngine` folder (the models in it are the largest part), `~/.local/share/qengine` (the CUDA Toolkit), `~/.cache/qengine` (logs and small downloads) and `~/.config/qengine` (your answers).
