# Live Tamil Captions

A self-hosted system that listens to Tamil TV dialogue through an iPad and shows live Tamil captions to a viewer with hearing loss.

## People

**Viewer**:
The person who reads the **Captions** on the iPad while watching TV; reads Tamil only.
_Avoid_: User, client

**Operator**:
The person who runs the server and chooses the **Model** and **Caption** settings.
_Avoid_: Admin, user

## Audio and captions

**Session**:
One live captioning run from Start to Stop on a **Viewer**'s screen; stopping a **Session** discards any unfinished buffered audio immediately.
_Avoid_: Client, connection

**Chunk**:
A slice of buffered audio from a **Session** sent to the **Model** in one go, ended either by a pause in speech or by reaching the maximum **Chunk** duration.
_Avoid_: Segment, window, frame

**Overlap**:
The tail of one **Chunk** that is repeated at the start of the next when a **Chunk** reaches its maximum duration, so words cut mid-speech are not lost.

**Phrase**:
A piece of text and speech-confidence score decoded by the **Model** from within a **Chunk** before **Hallucination** filtering.
_Avoid_: Segment

**Caption**:
One line of Tamil text produced from the surviving **Phrases** of a single **Chunk** and shown to the **Viewer**.
_Avoid_: Subtitle, transcript line

**Model**:
The speech recognition model that decodes a **Chunk** into **Phrases**; exactly one is active at a time.
_Avoid_: Engine

**Hallucination**:
A **Phrase** the **Model** produces when nobody is speaking, typically a stock greeting like "வணக்கம்!" over music or noise.

## Caption repair

**Repetition collapse**:
Reducing a word the **Model** repeated three or more times in a row within a **Caption** to a single occurrence.

**Overlap trim**:
Removing words at the start of a **Caption** that repeat the end of the previous **Caption** because of **Overlap**.

**Pure-Tamil words**:
An optional setting that replaces English loanwords written in Tamil script with native Tamil words using the **Loanword map**.
_Avoid_: Tanglish cleanup, cleanup

**Loanword map**:
The mapping of English loanwords and spoken Tanglish phrases written in Tamil script to their native Tamil replacements used by **Pure-Tamil words**, including topic-dependent rules inferred from current or recent **Captions**.
_Avoid_: Glossary

**Duplicate suppression**:
Dropping a **Caption** when an identical **Caption** was already shown in the same **Session** within a short time span.
