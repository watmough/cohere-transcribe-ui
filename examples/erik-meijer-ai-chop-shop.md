# The AI Chop Shop: Everything You Ship Will Be Stolen

**Source:** `https://youtu.be/JCUUAS0cEDc`  
**Length:** 33:09  
**Participants:** Erik Meijer  
**Transcribed by:** CohereLabs/cohere-transcribe-2.0 · **Summarized by:** qwen3.8:27b

## Summary

Erik Meijer, speaking at AI Native Dev in Brooklyn, argues that AI will make all software hyper-personalized and cheap, rendering generic applications obsolete. He proposes using partial evaluation and the three Futamura projections to 'chop up' existing software, strip away all dependencies, and generate bespoke applications. He contends that IP protection is becoming irrelevant because patents and copyright require human authors, so AI-generated code is legally free to copy. Meijer demonstrates how LLMs already function as partial evaluators, enabling recursive self-improvement where a model rewrites another model's weights and architecture. He cites the MIT paper 'Sparks of Weight Space Programming' as academic validation of his ideas and predicts that by January 2027 a startup will announce a system using partial evaluation and Futamura projections for recursive self-improvement. His closing message: software is free, you are too stupid to write it, and that is an opportunity, not a threat.

## Key points

- **[00:50]** After leaving Meta in 2023, Meijer pitched a startup based on hyper-personalized software using partial evaluation and Futamura projections, but was laughed out of every room.
- **[02:03]** Three months after giving away his idea of using formal methods to verify AI-generated software, Anthropic adopted the same approach and startups in the space raised $75 million.
- **[03:50]** Claude Cowork resembles his 2023 vision of personalized software, but Meijer argues it is more about orchestrating existing tools than truly specializing them.
- **[06:08]** AI and robotics will enable a 'second industrial revolution' where everything becomes custom and cheap, unlike the first industrial revolution which made things cheap but generic.
- **[07:47]** The Postgres 19 delay is caused by bugs in human-written code that AI is now finding, not by AI itself; Meijer argues AI writes better code than 99.99% of human developers.
- **[09:43]** The safest code is the code you never run; partial evaluation lets you statically link all dependencies into a bespoke application and eliminate 90% of bug-ridden library code.
- **[10:09]** Open source is no longer valuable because code is now cheap to generate; there is no need to reuse someone else's code when you can rewrite it from scratch.
- **[11:33]** Tokens scale but humans don't; companies should replace human developers with AI tokens because that is what actually scales.
- **[17:01]** Patents require human inventors and copyright requires human authors, so AI-generated code cannot be protected; once AI is in the loop, the code is legally free.
- **[19:23]** The three Futamura projections are 'the most beautiful computer science ever' and provide a mathematically sound framework for recursive self-improvement.
- **[28:09]** An LLM is simultaneously an interpreter (prompt + input → output) and a partial evaluator (it can specialize code), meaning it can be fed to itself to produce a compiler generator.
- **[31:56]** Meijer predicts that by January 2027 a startup will announce a system using partial evaluation and Futamura projections to achieve recursive self-improvement.

## Action items

- [ ] Ask Claude to partially evaluate and remove React (or other) dependencies from your application, re-implementing only the needed pieces inline.
- [ ] Try the MNIST partial evaluation exercise: ask Claude to specialize a digit-recognition neural net to only recognize digits 0–4, hacking the weights and architecture.
- [ ] Read the MIT paper 'Sparks of Weight Space Programming' on LLMs hacking weights.

## Open questions

- Are we legally allowed to rewrite and redistribute existing software using AI, given that patents and copyright require human authors?
- How does Anthropic implement recursive self-improvement, and is partial evaluation the mechanism?
- Can partial evaluation be reliably applied to very large, real-world codebases (e.g., a full database engine) rather than just toy examples?

## Key moments

### [02:48] Original 2023 pitch deck

Meijer shows a slide from his original startup pitch deck, acknowledging it 'looks like crap,' illustrating the generic-to-personalized software vision he was trying to sell.

![Original 2023 pitch deck](erik-meijer-ai-chop-shop/01-02-48.jpg)

### [04:47] Custom vs. generic, expensive vs. cheap graph

A graph showing the historical shift from custom/expensive (pre-industrial) to generic/cheap (industrial revolution) to marketing-driven fake exclusivity, with AI predicted to bring custom and cheap together.

![Custom vs. generic, expensive vs. cheap graph](erik-meijer-ai-chop-shop/02-04-47.jpg)

### [07:47] Postgres 19 delay headline

A screenshot of a headline reading 'Postgres 19 is late and it's AI's fault,' which Meijer uses to argue the real problem is human-written bugs that AI is now exposing.

![Postgres 19 delay headline](erik-meijer-ai-chop-shop/03-07-47.jpg)

### [10:09] 'Open source is useless'

A bold slide declaring open source is no longer valuable because code generation is now cheap; the era of reusing others' code is over.

!['Open source is useless'](erik-meijer-ai-chop-shop/04-10-09.jpg)

### [21:08] Partial evaluation function example

A concrete two-parameter function is shown, and Meijer prompts Claude to partially evaluate it for n=5, producing a specialized program with the constant hardwired in and the dependency removed.

![Partial evaluation function example](erik-meijer-ai-chop-shop/05-21-08.jpg)

### [26:50] Futamura projections diagram

The three projections are laid out: partial evaluator + interpreter → compiler; partial evaluator + partial evaluator → compiler generator. Meijer calls it the pinnacle of computer science.

![Futamura projections diagram](erik-meijer-ai-chop-shop/06-26-50.jpg)

### [29:16] MNIST neural net specialization

Meijer demonstrates asking Claude to partially evaluate an MNIST digit-recognition network so it only recognizes digits 0–4, with the model hacking the weights and architecture to produce a smaller specialized net.

![MNIST neural net specialization](erik-meijer-ai-chop-shop/07-29-16.jpg)

### [31:56] January 2027 prediction

The final slide shows a date—January 2027—predicting a startup announcement using partial evaluation and Futamura projections for recursive self-improvement, with Meijer claiming to be 'a messenger from the future.'

![January 2027 prediction](erik-meijer-ai-chop-shop/08-31-56.jpg)

## Quotes

> **[09:43]** “The safest code is the code that you never run.”

> **[10:09]** “Open source is useless.”

> **[11:33]** “Tokens scale, but humans don't.”

> **[18:32]** “If your business requires lawyers to win, you've already lost.”

> **[19:23]** “This is the most beautiful computer science ever.”

> **[32:25]** “You're too stupid to write it. Don't get depressed.”
