"""Title card + recorded frames + end card, voice clips at scene marks, burned-in captions -> media/carefund_demo.mp4
python video/assemble.py <frames_dir>"""
import json, re, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
F = Path(sys.argv[1]); TL = json.load(open(F / "timeline.json"))
TITLE, END = 3.0, 5.0
W, H = 1920, 1080
font = lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf" if b else "C:/Windows/Fonts/segoeui.ttf", s)

Image.open("media/00_cover_1600x900.png").convert("RGB").resize((W, H), Image.LANCZOS).save(F / "title.jpg", quality=92)
end = Image.new("RGB", (W, H), (251, 244, 238)); d = ImageDraw.Draw(end)
d.text((160, 250), "Care", font=font(120, True), fill=(34, 34, 34)); d.text((160 + d.textlength("Care", font=font(120, True)), 250), "Fund", font=font(120, True), fill=(196, 84, 44))
d.text((160, 410), "A fundraising goal for every rescue pet.", font=font(56), fill=(60, 60, 60))
for k, (lab, url) in enumerate([("Live demo", "saiprakash3-ai.github.io/carefund"), ("Code", "github.com/Saiprakash3-ai/carefund"),
                                ("Notebook", "kaggle.com/code/saiprakashnayak")]):
    y = 560 + k * 90
    d.text((160, y), lab, font=font(44, True), fill=(196, 84, 44)); d.text((520, y), url, font=font(44), fill=(34, 34, 34))
d.text((160, 880), "Grouped CV QWK 0.431 (95% CI 0.408–0.451) · 80% range, 80.2% coverage", font=font(36), fill=(110, 110, 110)); d.text((160, 940), "Hosting RM 0–5 / month per 1,000 users · ~98% of each gift reaches the rescuer", font=font(36), fill=(110, 110, 110))
end.save(F / "end.jpg", quality=92)

fr = TL["frames"]; lines = [f"file 'title.jpg'", f"duration {TITLE}"]
for (t, f), (t2, _) in zip(fr, fr[1:] + [(TL["end"] + 0.2, None)]):
    lines += [f"file '{f}'", f"duration {max(t2 - t, 0.01):.4f}"]
lines += ["file 'end.jpg'", f"duration {END}", "file 'end.jpg'"]
(F / "list.txt").write_text("\n".join(lines))
total = TITLE + TL["end"] + 0.2 + END

nar = json.load(open("video/narration.json", encoding="utf-8"))
def ts(x): h, r = divmod(x, 3600); m, s = divmod(r, 60); return f"{int(h)}:{int(m):02d}:{s:05.2f}"
ass = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "", "[V4+ Styles]",
       "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
       "Style: Cap,Segoe UI,44,&H00FFFFFF,&H00FFFFFF,&H30000000,&H30000000,0,0,0,0,100,100,0,0,3,14,0,2,160,160,48,1", "",
       "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
inputs, filt = [], []
for k, s in enumerate(nar):
    start = TITLE + TL["marks"][s["id"]]
    d_ = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f"video/{s['id']}.mp3"]).decode())
    inputs += ["-i", f"video/{s['id']}.mp3"]; ms = int(start * 1000)
    filt.append(f"[{k + 1}:a]adelay={ms}|{ms}[a{k}]")
    sents = [x for x in re.split(r"(?<=[.!?])\s+", s["text"]) if x]; n = sum(len(x) for x in sents); t = start
    for x in sents:
        dt = d_ * len(x) / n
        ass.append(f"Dialogue: 0,{ts(t)},{ts(t + dt)},Cap,,0,0,0,,{x}"); t += dt
(F / "cap.ass").write_text("\n".join(ass), encoding="utf-8")
filt.append("".join(f"[a{k}]" for k in range(len(nar))) + f"amix=inputs={len(nar)}:normalize=0,apad,atrim=0:{total:.2f}[aout]")
filt.append("[0:v]fps=30,scale=1920:1080:flags=lanczos,format=yuv420p,subtitles=cap.ass[vout]")
out = Path("media/carefund_demo.mp4").resolve()
cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.txt"] + \
      [a if not a.startswith("video/") else str(Path(a).resolve()) for a in inputs] + \
      ["-filter_complex", ";".join(filt), "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
       "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-t", f"{total:.2f}", str(out)]
subprocess.run(cmd, cwd=F, check=True)
print("wrote", out, "duration", round(total, 1))
