# pdf2audiobook

Turns a PDF or EPUB you own into one tagged MP3 per chapter. The voice ([Kokoro](https://github.com/thewh1teagle/kokoro-onnx)) runs offline on the CPU.

It finds chapters three ways (bookmarks, page headings, the contents page) and keeps whichever finds the most. Running headers, page numbers and broken line wraps are cleaned up before anything is spoken.

## Setup

Install `ffmpeg` and `pdftotext` (poppler-utils), then:

```bash
./setup.sh    # virtualenv, plus about 350 MB of voice model
```

## Use

```bash
./pdf2audiobook BOOK.pdf --list               # the track plan
./pdf2audiobook BOOK.pdf --sample OUT.mp3     # about 60 seconds of the first track
./pdf2audiobook BOOK.pdf -o DIR --voice am_echo --only 1,3-5
```

MIT licensed. The voice model is downloaded separately and has its own licence.
