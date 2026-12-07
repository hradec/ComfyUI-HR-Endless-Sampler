"""The one prompt structure a render, its editor and its preview all speak.

A render's prompts are a list of chunks, and every chunk carries three things:

    chunk -> [video, audio, [sub-chunk, sub-chunk, ...]]

Each of those entries is a **full** H3 prompt: the same sections a chunk prompt has, so any
of them can be edited on its own without turning into a different kind of object. The only
part that differs between them is what that stage is asked to render.

One producer owns the structure at a time:

* the internal cutter builds it from the source prompt and the layout,
* a ``LegacyChunkPrompts`` pre-production node overwrites it from its editor text,
* a Gemma director produces it turn by turn.

Consumers never know which of them ran: the sampler reads the stage and sub-chunk texts it
executes, the editor edits the text form of the same structure, and the preview shows exactly
those texts. A render with no audio stage, or no sub-chunks, still uses this shape: the audio
entry is then the chunk's own text and the sub-chunk list holds one entry of the chunk's length.
"""

import hashlib
import re


class ChunkPromptBundle:
    """One render's chunk prompts, addressable by chunk, stage and sub-chunk.

    The text form is this structure's serialization, not a second structure: ``parsed`` and
    ``formatted`` are the only places that know about markers, so an edited editor text and a
    cutter-built plan cannot describe the same render differently.
    """

    CHUNK_MARKER = "--8<--[ Chunk %d ]--8<--------8<---------8<--------"
    PHASE_MARKER = "--8<--[ Chunk %d.%d ]--8<--------8<---------8<--------"
    AUDIO_MARKER = "--8<--[ Chunk %d audio ]--8<--------8<---------8<--------"
    CHUNK_PATTERN = r"(?m)^--8<--\[ Chunk ([1-9][0-9]*) \]--8<--------8<---------8<--------[ \t]*\r?$"
    PHASE_PATTERN = r"(?m)^--8<--\[ Chunk ([1-9][0-9]*)\.([1-9][0-9]*) \]--8<--------8<---------8<--------[ \t]*\r?$"
    AUDIO_PATTERN = r"(?m)^--8<--\[ Chunk ([1-9][0-9]*) audio \]--8<--------8<---------8<--------[ \t]*\r?$"

    def __init__(self, chunks=None):
        """Hold the chunks in render order; each one is a dict of video, audio and sub-chunk texts."""
        self.chunks = list(chunks or [])

    def __len__(self):
        """Report how many chunks this bundle describes."""
        return len(self.chunks)

    @classmethod
    def from_chunks(cls, videos, audio=None, subchunks=None):
        """Build a bundle from the texts a producer has, defaulting every stage to the chunk's own.

        A stage with nothing of its own is not an absence: the render still asks for an audio
        prompt and still prompts each sub-chunk, so both default to the chunk text. That default is
        what makes a non-TaoMate render one sub-chunk long instead of a second code path.
        """
        built = []
        for index, video in enumerate(videos or []):
            text = str(video or "").strip()
            spoken = ""
            if audio is not None and index < len(audio):
                spoken = str(audio[index] or "").strip()
            phases = []
            if subchunks is not None and index < len(subchunks):
                phases = [str(item or "").strip() for item in (subchunks[index] or ())]
            built.append({"number": index + 1, "video": text, "audio": spoken, "subchunks": phases})
        return cls(built)

    @classmethod
    def parsed(cls, text):
        """Read a bundle out of the editor's text form, rejecting anything that is not one.

        A section is optional: a chunk with no audio marker has no audio of its own and uses its
        own text there, and a sub-chunk marker with an empty box stays an empty entry so the editor
        can still show the box it will be typed into.
        """
        parts = re.split(cls.CHUNK_PATTERN, str(text or ""))
        if parts[0].strip() or len(parts) < 3:
            raise ValueError("Generate chunk prompts first, or use the exact Chunk N delimiter.")
        chunks = []
        for index in range(1, len(parts), 2):
            if int(parts[index]) != len(chunks) + 1:
                raise ValueError("Chunk prompts must be nonempty and numbered consecutively from Chunk 1.")
            block = parts[index + 1]
            spoken, block = cls._split_audio(len(chunks) + 1, block)
            video, phases = cls._split_phases(len(chunks) + 1, block)
            if not video:
                raise ValueError("Chunk prompts must be nonempty and numbered consecutively from Chunk 1.")
            chunks.append({"number": len(chunks) + 1, "video": video, "audio": spoken, "subchunks": phases})
        return cls(chunks)

    @classmethod
    def _split_audio(cls, number, block):
        """Cut one chunk's teacher-audio prompt out of its block, returning it and what is left."""
        sections = re.split(cls.AUDIO_PATTERN, block)
        remainder = sections[0]
        spoken = ""
        for position in range(1, len(sections), 2):
            if int(sections[position]) != int(number):
                raise ValueError("A teacher-audio prompt must belong to the chunk it follows.")
            if sections[position + 1].strip():
                # The audio section ends where the sub-chunk sections begin: those still belong to
                # the chunk, so they go back into the block they were cut out of.
                heard = sections[position + 1]
                following = re.search(cls.PHASE_PATTERN, heard)
                if following:
                    spoken = heard[:following.start()].strip() or spoken
                    remainder += heard[following.start():]
                else:
                    spoken = heard.strip() or spoken
            if position + 2 < len(sections):
                remainder += sections[position + 2]
        return spoken, remainder

    @classmethod
    def _split_phases(cls, number, block):
        """Cut one chunk's sub-chunk prompts out of its block, returning its own text and them."""
        sections = re.split(cls.PHASE_PATTERN, block)
        video = sections[0].strip()
        phases = {}
        for position in range(1, len(sections), 3):
            if int(sections[position]) != int(number):
                raise ValueError("Sub-chunk prompts must belong to the chunk they follow.")
            phases[int(sections[position + 1])] = sections[position + 2].strip()
        # A box the owner never wrote stays an empty entry at its own position: the list is indexed
        # by phase number, so one authored sub-chunk cannot slide onto the phase before it.
        ordered = [""] * (max(phases) if phases else 0)
        for phase_number, text in phases.items():
            ordered[phase_number - 1] = text
        return video, ordered

    def formatted(self):
        """Write the bundle back out in the editor's text form, markers and all."""
        blocks = []
        for chunk in self.chunks:
            number = int(chunk["number"])
            block = self.CHUNK_MARKER % number + "\n" + str(chunk["video"])
            spoken = str(chunk.get("audio") or "").strip()
            if spoken:
                block += "\n" + self.AUDIO_MARKER % number + "\n" + spoken
            for index, phase in enumerate(chunk.get("subchunks") or (), 1):
                text = str(phase or "").strip()
                if not text:
                    continue
                block += "\n" + self.PHASE_MARKER % (number, index) + "\n" + text
            blocks.append(block)
        return "\n\n".join(blocks)

    def chunk_count(self):
        """Report how many chunks this bundle holds, for the checks that compare it with a plan."""
        return len(self.chunks)

    def _chunk(self, number):
        """Return one chunk's own record, refusing a number this bundle does not describe."""
        position = int(number) - 1
        if position < 0 or position >= len(self.chunks):
            raise ValueError("No prompt for Chunk %d; regenerate prompts for the current duration." % int(number))
        return self.chunks[position]

    def video(self, number):
        """Return the text the video stage renders one chunk with."""
        return str(self._chunk(number)["video"])

    def audio(self, number):
        """Return the text the teacher-audio stage renders one chunk with, its own or the chunk's."""
        chunk = self._chunk(number)
        return str(chunk.get("audio") or chunk["video"])

    def subchunks(self, number):
        """Return one chunk's sub-chunk texts in phase order, each one a full prompt."""
        chunk = self._chunk(number)
        listed = [str(item or "").strip() for item in (chunk.get("subchunks") or ())]
        return listed

    def subchunk(self, number, phase):
        """Return one phase's own text, falling back to the chunk's text where it has none."""
        listed = self.subchunks(number)
        position = int(phase) - 1
        if 0 <= position < len(listed) and listed[position]:
            return listed[position]
        return self.video(number)

    def video_texts(self):
        """Return every chunk's video text, in render order."""
        return [self.video(chunk["number"]) for chunk in self.chunks]

    def audio_texts(self):
        """Return every chunk's teacher-audio text, in render order."""
        return [self.audio(chunk["number"]) for chunk in self.chunks]

    def digest(self):
        """Name what this bundle asks a render to say, so a stored result cannot stand in for it.

        The audio texts are what a stored teacher pass is keyed by: they are what the stage hears,
        so an edit to one chunk's audio has to be part of the name that pass is reused under.
        """
        spoken = "\n\x1f\n".join(self.audio_texts())
        return hashlib.sha256(spoken.encode("utf-8")).hexdigest()

    def to_json(self):
        """Describe the bundle for the preview and the editor, which hold no render state."""
        return {
            "version": 1,
            "chunks": [
                {
                    "number": int(chunk["number"]),
                    "video": str(chunk["video"]),
                    "audio": str(chunk.get("audio") or ""),
                    "subchunks": [str(item or "") for item in (chunk.get("subchunks") or ())],
                }
                for chunk in self.chunks
            ],
        }
