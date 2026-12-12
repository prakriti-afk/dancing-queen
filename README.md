# Dancing Queen: freestyle dance coach

A browser app that judges freestyle dance. Record yourself with the front or back camera while a YouTube song plays, or upload a video.
The app tracks your body (MediaPipe pose), listens for the beat, scores musicality (40%), vocabulary, technique and
execution (20% each) out of 10, and shows up to five slow-motion review clips with a blue stick figure (you) and a
yellow one (the improved move).

Everything runs on the dancer's own device. Videos are never uploaded.

Live site: https://prakriti-afk.github.io/dancing-queen/

- `index.html`: page and Festival of Defiance theme
- `lib/record.js`: camera recording and the YouTube player
- `lib/app.js`: pose tracking, results page and review clips
- `lib/quality.js`: the four scoring criteria
- `lib/review.js`: finds the moments to improve and draws the improved pose
- `lib/beats.js`, `lib/scoring.js`: beat tracking and body measurements

Fonts: Troika by Joël Carrouché (free licence, see `fonts/TROIKA-LICENSE.txt`), League Spartan and Edu QLD Beginner (SIL Open Font Licence).
Pose model and runtime: MediaPipe Tasks Vision 1.3.0 (Apache 2.0).
