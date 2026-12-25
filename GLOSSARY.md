# Live Tamil Captions

A self-hosted system that listens to Tamil TV dialogue and household conversation through an iPad and shows live Tamil captions to a viewer with hearing loss.

## People

**Viewer**:
The person who reads the **Captions** on the iPad during TV viewing or household conversation; reads Tamil only.
_Avoid_: User, client

**Operator**:
The person who runs the server and chooses the **Model** and **Caption** settings.
_Avoid_: Admin, user

## Audio and captions

**Session**:
One live captioning run from Start to Stop on a **Viewer**'s screen, with at most one active **Session** per **Viewer** device. Stopping a **Session** or switching the **Model** clears unfinished audio, **Overlap**, **Duplicate suppression**, and recent-**Caption** topic context immediately, and audio arriving while no **Model** is active is discarded until one is ready.
_Avoid_: Client, connection

**Chunk**:
A slice of buffered audio from a **Session** sent to the **Model** in one go, ended either by a pause in speech or by reaching the maximum **Chunk** duration.
_Avoid_: Segment, window, frame

**Overlap**:
The tail of one **Chunk** that is repeated at the start of the next when a **Chunk** reaches its maximum duration, so words cut mid-speech are not lost.

**Phrase**:
A piece of text with no-speech and word-confidence scores decoded by the **Model** from within a **Chunk** before **Hallucination** filtering.
_Avoid_: Segment

**Caption**:
One line of Tamil text produced from the surviving **Phrases** of a single **Chunk** and shown to the **Viewer**.
_Avoid_: Subtitle, transcript line

**Model**:
The speech recognition model that decodes a **Chunk** into **Phrases**; at most one is active at a time.
_Avoid_: Engine

**Hallucination**:
A **Phrase** the **Model** produces when nobody is speaking—typically a stock greeting like "வணக்கம்!" or low-confidence text over music or noise—distinguished from confident speech over TV background music.

## Caption repair

**Repetition collapse**:
Reducing a word the **Model** repeated three or more times in a row within a **Caption** to a single occurrence.

**Overlap trim**:
Removing words at the start of a **Caption** that repeat the end of the previous **Caption** because of **Overlap**.

**Pure-Tamil words**:
An optional setting that replaces English loanwords and spoken phrases written in Tamil script with native Tamil words using the **Loanword map**.
_Avoid_: Tanglish, Tanglish cleanup, cleanup

**Loanword map**:
The mapping of English words and multi-word phrases spoken in Tamil conversation and written in Tamil script to their native Tamil replacements used by **Pure-Tamil words**, including topic-dependent rules inferred from the current or recent **Captions** within a **Session**.
_Avoid_: Glossary

**Homograph**:
An English loanword whose Tamil-script spelling is identical to a native Tamil word (such as "கால்" or "சேர்"); excluded as a standalone entry in the **Loanword map** and matched only inside multi-word phrases so native Tamil speech is never corrupted.

**Duplicate suppression**:
Dropping a **Caption** when an identical **Caption** was already shown in the same **Session** within a short time span.
