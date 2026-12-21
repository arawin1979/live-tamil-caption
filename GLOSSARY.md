# Live Tamil Captions

A self-hosted system that listens to Tamil TV dialogue through an iPad and shows live Tamil captions to a viewer with hearing loss.

## People

**Viewer**:
The person who reads the captions on the iPad while watching TV; reads Tamil only.
_Avoid_: User, client

**Operator**:
The person who runs the server and chooses the **Model** and caption settings.
_Avoid_: Admin, user

## Audio and captions

**Chunk**:
A slice of buffered audio sent to the **Model** in one go, ended either by a pause in speech or by reaching the maximum window length.
_Avoid_: Segment, window, frame

**Overlap**:
The tail of one **Chunk** that is repeated at the start of the next, so words cut at a boundary are not lost.

**Caption**:
One line of Tamil text produced from a single **Chunk** and shown to the **Viewer**.
_Avoid_: Subtitle, transcript line

**Model**:
The speech recognition model that turns a **Chunk** into a **Caption**; exactly one is active at a time.
_Avoid_: Engine

**Hallucination**:
Text the **Model** produces when nobody is speaking, typically a stock phrase like "வணக்கம்!" over music or noise.

## Caption repair

**Repetition collapse**:
Reducing a word the **Model** repeated three or more times in a row to a single occurrence.

**Overlap trim**:
Removing words at the start of a **Caption** that repeat the end of the previous **Caption** because of **Overlap**.

**Pure-Tamil words**:
An optional setting that replaces English loanwords written in Tamil script with native Tamil words.
_Avoid_: Tanglish cleanup, cleanup
