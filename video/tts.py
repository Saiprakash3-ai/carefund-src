import asyncio, json, subprocess, edge_tts
VOICE = "en-US-AndrewNeural"
async def main():
    for s in json.load(open("video/narration.json", encoding="utf-8")):
        c = edge_tts.Communicate(s["text"], VOICE, rate="+4%")
        await c.save(f"video/{s['id']}.mp3")
asyncio.run(main())
tot = 0
for s in json.load(open("video/narration.json", encoding="utf-8")):
    d = float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",f"video/{s['id']}.mp3"]).decode())
    tot += d; print(s["id"], round(d, 2))
print("total", round(tot, 1))
