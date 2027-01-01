"""Task X: the sheets to hand out. One page a person, every person another task, and a consent form with the same number.

python scripts/v18_sheets.py OUT.html --name "Your name" --contact "how people reach you" --until "31 December 2027" --who adults | pupils-too [--training-box] [--people 160] [--first 1]

Two things only the owner can decide, so they have no default or are off:  --who: only adults, or also pupils with a parent's signature.  --training-box: a separate box, not ticked beforehand, that allows training after the test.
Open OUT.html in a browser and print it (or print to PDF). It is made on this computer, so that your name and contact never get into the public repository."""
import argparse, html
from pathlib import Path

TOPICS = [("Why the sea tastes salty", "rain washes salt out of rocks; rivers carry it to the sea; water evaporates, salt stays; lakes with a river flowing out stay fresh"), ("How a bill becomes a law", "an idea is written down; it is read and discussed; people vote on it; it is signed; why it takes so long"), ("The water cycle", "evaporation; clouds; rain and snow; rivers and ground water; what the sun does"), ("Why we have seasons", "the Earth is tilted; it goes around the sun in a year; longer and shorter days; why summer is not the time we are closest to the sun"),
          ("What a fraction is, with two examples", "parts of a whole; top and bottom number; 1/2 and 2/4 are the same; how to add 1/3 and 1/6"), ("How bread rises", "flour, water, yeast, salt; yeast makes gas; the dough holds it; what heat does; what happens without salt"), ("The day a city gets its first train", "travel before the train; building the line; who is happy, who is not; what changes after ten years"), ("How to read a map", "north; the scale; what the colours mean; how to find the shortest way; a map on paper or on a phone"),
          ("Why leaves change colour", "green chlorophyll; days get shorter; yellow and red show; the leaf falls; trees that stay green"), ("Supply and demand with the example of umbrellas", "a rainy week; many buyers; the price goes up; more umbrellas are made; the sun comes back"), ("How a bicycle stays up", "turning wheels; steering a little all the time; speed helps; why it falls over when it stands"), ("The life of a river", "a small spring; fast in the mountains; slow and wide on flat land; the delta; people along the river"),
          ("Solve: a train leaves at 9:15 and travels 210 km at 84 km per hour", "write what you know; time is distance divided by speed; hours and minutes; when it arrives; check your answer"), ("Why some things float", "wood and stone; weight and volume; a ship made of steel; salt water and fresh water"), ("A newspaper report about a lost dog that came home", "where it was last seen; who looked for it; how it was found; what the owners said"), ("The parts of a plant and what they do", "roots; stem; leaves; flower; seeds; what happens if one part is missing"),
          ("How a vaccine works", "the body learns; it remembers; why a second dose can help; what it cannot do"), ("Percent: a jacket for 80 dollars is 15 percent off", "what percent means; find 10 percent, then 5 percent; take it away; add 13 percent tax; check"), ("What makes a good friend, a short essay", "listening; being honest; small things; arguments and how they end; one invented example"), ("Volcanoes", "hot rock below; pressure; lava and ash; why people still live nearby; warning signs"),
          ("How to make a simple circuit", "battery, wire, lamp; a closed loop; a switch; what happens with two lamps; be careful with the wall socket"), ("Why ancient cities grew beside rivers", "water; fields; boats; floods; walls and markets"), ("A review of a book or film you know well", "what it is about, without the end; what worked; what did not; who should read or see it"), ("Photosynthesis", "light, water, air; sugar and oxygen; where it happens; why plants matter to us"),
          ("How to study for an exam in one week", "what to do first; short breaks; testing yourself; sleep; the evening before"), ("The area of an L-shaped room", "draw it; cut it into two rectangles; 5 by 4 metres and 3 by 2 metres; add; how many tiles of half a metre"), ("Why languages borrow words", "trade; neighbours; food; new machines; three examples you know"), ("How sound travels", "something shakes; air carries it; a wall and an echo; why there is no sound in space; thunder after lightning"),
          ("Should school start later? Arguments for and against", "sleep; buses; sport in the afternoon; parents who work; what you think and why"), ("How glass is made", "sand; great heat; blowing and pouring; colours; using old glass again"), ("The food chain in a lake", "tiny plants; small animals; fish; birds; what happens when one is missing"), ("Notes from a lesson about the Moon", "it shines with the light of the sun; why it changes shape; one month; high and low tide; the same side always faces us"),
          ("How to divide 1,248 by 8 without a calculator", "split the number; 1,200 and 48; each part by 8; add; check by multiplying"), ("What an interview with a baker would be like", "getting up early; the favourite bread; what went wrong once; advice; write questions and answers"), ("Why we need bees", "flowers and pollen; fruit; honey; what harms them; what a small garden can do"), ("How a story is built", "beginning; problem; highest point; end; explain it with a fairy tale"),
          ("Hot and cold: how heat moves", "a spoon in soup; warm air rises; the sun; what a coat does"), ("A plan for a small garden", "what grows in sun and shade; when to sow; water; a list for spring, summer and autumn; what it costs"), ("The difference between weather and climate", "today and thirty years; one cold day proves little; how it is measured; why both matter"), ("How money replaced swapping", "a fisherman and a shoemaker; the problem with swapping; shells, coins, paper; paying by phone")]
WAYS = ["Write it like a homework answer, in full sentences.", "Write it like your own notes from a lesson: short lines, a heading, arrows or underlining if you like.", "Write it like a letter to a friend who missed the lesson.", "Write it in numbered points, then two or three sentences about what you think."]
PAPER = ["lined paper", "plain paper", "squared paper"]
PEN = ["your usual pen", "a blue pen", "a pencil", "a black pen"]


def task(i):
    """Person i (from 1): topic, points, way, paper, pen. No two of the first 160 people get the same topic in the same way."""
    k = i - 1; t, points = TOPICS[k % 40]; return t, points, WAYS[(k + k // 40) % 4], PAPER[(k + k // 3) % 3], PEN[(k // 2) % 4]


STYLE = """@page{margin:13mm 17mm}body{font:10.6pt/1.33 Arial,Helvetica,sans-serif;color:#111;margin:0}section{page-break-after:always;break-after:page;max-width:180mm;margin:0 auto}h1{font-size:18pt;margin:0 0 2mm}h2{font-size:12pt;margin:3.4mm 0 .8mm}p{margin:0 0 2mm}ul,ol{margin:0 0 2mm;padding-left:6mm}li{margin-bottom:.5mm}
.no{float:right;border:1.2pt solid #111;padding:1.5mm 4mm;font-size:13pt;font-weight:bold}.task{border:1.2pt solid #111;padding:3mm 4mm;margin:2mm 0 3mm}.task b{font-size:12.5pt}.line{border-bottom:.8pt solid #111;display:inline-block;height:7mm}.small{font-size:9.6pt}.box{display:inline-block;width:4mm;height:4mm;border:1pt solid #111;margin-right:2mm;vertical-align:-.6mm}"""


def sheet(i, name, contact, until, training=False):
    t, points, way, paper, pen = task(i); e = html.escape
    return f"""<section><div class="no">Number {i:03d}</div><h1>One handwritten page, please</h1>
<p>We are testing a computer program that tries to tell real handwriting from pictures made by AI. It must never accuse a real person. To check that, we need pages from people it has never seen. Thank you for helping.</p>
<h2>1. Write one page by hand</h2>
<div class="task"><b>{e(t)}</b><br>{e(way)}<br>Some points you can use: {e(points)}.<br>Use {paper} and {pen} if you have them. Something else is fine too.</div>
<ul><li>In your own words, 10 to 15 lines. Do not copy a text. Right or wrong does not matter, and nobody gives marks.</li><li>Write the way you always write. Not extra neat. Crossing out is fine.</li><li><b>Nothing private on the page:</b> no name, no school, no address, nothing about real people. Do not write the number on it.</li></ul>
<h2>2. Take two photos with your own phone</h2>
<ul><li>Photo 1: in daylight, from above, the whole page.</li><li>Photo 2: somewhere else, for example in the evening under a lamp, the way you would quickly send homework.</li><li>Use the normal camera. No scanner app, no filter, no cropping, no editing.</li><li>iPhone: first choose Settings, Camera, Formats, Most Compatible. Then the picture is a JPG.</li></ul>
<h2>3. One scan</h2>
<p>Scan the page with a real scanner or copier and save it as JPG or PNG (not PDF), at 300 dpi if you can choose. No scanner? Give us the sheet of paper, we scan it and give it back or destroy it, as you like.</p>
<h2>4. Send the three pictures</h2>
<p>To {e(name)}: {e(contact)}. Best by cable or USB stick. By e-mail only if you are fine with this: your e-mail provider and ours keep a copy until the e-mail is deleted. Send the original files, please not by chat, it makes pictures small. Say your number, {i:03d}, and put the word "scan" into the name of the scan. Send the first pictures you took, also if they are not perfect.</p>
<h2>What happens with your page</h2>
<ul class="small"><li>It stays private: we keep it on one computer, not in the cloud. It is not published, not sold, not given to anybody. If you sent an e-mail, we delete ours and you can delete yours.</li><li>A program looks at it in one test. It is not used to train the program{", unless you tick the extra box on the form" if training else ""}. We are interested in the handwriting, not in what you wrote.</li><li>Place, time and phone data are removed from the pictures. Your name is kept apart from them, in another place.</li><li>Only counts are published, such as "0 of 150 people were wrongly flagged". Nobody can recognise you in them.</li><li><b>Want it deleted?</b> Tell us your number at any time, without a reason. Your pictures, your paper and your line in the list are then deleted. After the test has been run its counts stay, they hold nothing about you.</li><li>Everything is deleted by {e(until)} at the latest. Saying no, or stopping, has no disadvantage of any kind.</li></ul></section>"""


def consent(i, name, contact, until, pupils=True, training=False):
    e = html.escape; f = lambda w: f'<span class="line" style="width:{w}mm"></span>'
    return f"""<section><div class="no">Number {i:03d}</div><h1>Consent</h1>
<p>Project: a program that tells real handwriting from pictures made by AI. Responsible: {e(name)}, {e(contact)}.</p>
<h2>What I give</h2><p>One page that I wrote by hand, as one scan and two photos.</p>
<h2>What it is used for</h2><p>Only to test whether the program wrongly takes real handwriting for AI. {"It is not used to train a program, unless I tick the last box below." if training else "It is not used to train a program."} It is not used to find out who I am, what I am like, or how well I did the task.</p>
<h2>Who sees it</h2><p>Only the people who run the test, and only if it is needed, for example to scan the paper. It is kept on one computer, not in the cloud, and is not given to anybody. (If I send it by e-mail, the e-mail providers hold a copy until the e-mail is deleted.) Results are published as counts only.</p>
<h2>How long</h2><p>Until the test is finished, at the latest until {e(until)}. Then the pictures, the paper and the list with my name are deleted.</p>
<h2>My rights</h2><p>I take part of my own free will. I can say no, and I can stop at any time without giving a reason and without any disadvantage. I can ask what is stored about me. If I give my number, everything is deleted. Once the test has been run, its counts cannot be changed any more, but they hold nothing that points to me.</p>
<p style="margin-top:5mm"><span class="box"></span>I have read this page or somebody read it to me, and my questions were answered.</p><p><span class="box"></span>I wrote the page myself. There is nothing private about me or others on it.</p><p><span class="box"></span>I have never given handwriting to this project before.</p><p><span class="box"></span>I agree that my page is used as described here.</p>
{'<p><span class="box"></span>I am 18 or older. <span class="small">(If not: a parent or guardian must sign as well, and the young person must want to take part too.)</span></p>' if pupils else '<p><span class="box"></span>I am 18 or older. <span class="small">(Only adults can take part.)</span></p>'}
{'<p><b>Extra, only if you like:</b> <span class="box"></span>After the test my page may also be used to train the program. <span class="small">(Leave it empty and nothing changes for you. What a program has learned cannot be taken out again.)</span></p>' if training else ''}
<p style="margin-top:7mm">Name {f(70)} &nbsp; Date {f(35)}</p><p>Signature {f(88)}</p>{f'<p style="margin-top:5mm">Only if younger than 18, parent or guardian:</p><p>Name {f(70)} &nbsp; Signature {f(60)}</p>' if pupils else ''}
<p class="small" style="margin-top:6mm">One signed copy is for you, one for us. Ours is kept apart from the pictures.</p></section>"""


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--name", required=True); ap.add_argument("--contact", required=True); ap.add_argument("--until", required=True); ap.add_argument("--who", choices=["adults", "pupils-too"], required=True); ap.add_argument("--training-box", action="store_true"); ap.add_argument("--people", type=int, default=160); ap.add_argument("--first", type=int, default=1); o = ap.parse_args(argv); out = Path(o.out).resolve()
    if any((a / ".git").exists() for a in out.parents) and "[" not in o.name: raise SystemExit("stopped: this would put your name and contact into a code repository. Choose a folder outside it")
    if not 1 <= o.first <= o.first + o.people - 1 <= 160: raise SystemExit("stopped: there are 160 different tasks, numbers 1 to 160")
    out.write_text(f"<!doctype html><html lang=en><meta charset=utf-8><title>Handwriting sheets</title><style>{STYLE}</style><body>" + "".join(sheet(i, o.name, o.contact, o.until, o.training_box) + consent(i, o.name, o.contact, o.until, o.who == "pupils-too", o.training_box) for i in range(o.first, o.first + o.people)) + "</body></html>", encoding="utf-8"); print(f"{o.people} sheets and {o.people} consent forms in {out.name}. Open it in a browser and print")


if __name__ == "__main__":
    main()
