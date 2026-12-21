"""Prepare the 200-order Homework 3 dataset (Option A: Orange Tabby Kitten Stickers).

Reads examples/mediafactory/data/kids.csv (200 orders), keeps every row's id, name,
age, and wishlist intact, and populates the Module 1 worker's required text columns:
wish, greeting, and prompt.

Multi-item wishlists spotlight the first ("featured") gift cleanly in the 512x512
die-cut sticker while mentioning the full wishlist in wish and greeting.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

CHARACTER = (
    "a cute little orange tabby kitten with big round amber eyes, white paws, "
    "and a small red collar with a gold bell"
)
STYLE = (
    "bold clean dark outline, thick white sticker border, flat cel-shaded vector "
    "illustration, full body, centered composition, solid pure white background, "
    "no humans, no human faces, no text, no letters, no signatures, no logos, no brand names"
)

# Normalized primary item (lowercased, leading "a "/"an " stripped) -> (action phrase, visual item)
GIFT_SCENES: dict[str, tuple[str, str]] = {
    "art supplies": ("happily holding colorful paintbrushes and crayons beside", "a box of colorful art supplies"),
    "astronaut costume": ("proudly floating inside", "a cute white astronaut space suit and clear helmet"),
    "baking supplies": ("cheerfully wearing a tiny chef hat and whisking batter with", "colorful baking bowls, whisk, and measuring cups"),
    "ballet outfit": ("gracefully twirling on tiptoes wearing", "a pink ballet tutu outfit and ribbons"),
    "basketball": ("playfully dribbling and bouncing", "an orange basketball"),
    "beads": ("happily stringing a necklace from a tray of", "colorful shiny craft beads"),
    "bicycle": ("cheerfully pedaling", "a bright little bicycle"),
    "bike": ("cheerfully pedaling", "a bright little bicycle"),
    "binoculars": ("curiously peering through", "a pair of binoculars"),
    "board games": ("excitedly rolling dice beside", "a colorful tabletop board game with game pieces"),
    "bookcase": ("cozily sitting beside", "a wooden bookcase filled with colorful books"),
    "books": ("cozily curled up reading", "a stack of colorful picture books"),
    "building blocks": ("joyfully stacking", "colorful wooden building blocks"),
    "camera": ("playfully snapping a photo with", "a cute retro camera"),
    "camping gear": ("excitedly sitting with a backpack and lantern beside", "camping gear and a rolled camp mat"),
    "chess set": ("thoughtfully moving a pawn on", "a classic black-and-white wooden chess set"),
    "coding kit": ("curiously tinkering with", "a small laptop and colorful electronic coding kit"),
    "comic books": ("giggling excitedly while flipping through", "colorful illustrated comic books"),
    "construction toys": ("happily building with", "colorful plastic construction bricks and toy crane"),
    "crafts": ("cheerfully making paper stars with", "colorful craft scissors, glue, and paper craft supplies"),
    "dance shoes": ("joyfully tapping its paws while wearing", "shiny little dance shoes"),
    "design software": ("creatively sketching with a stylus on", "a colorful digital drawing tablet displaying bright shapes"),
    "diary": ("cozily writing with a pencil in", "a cute ribbon-bookmark diary notebook"),
    "dinosaurs": ("playfully roaring beside", "cute colorful toy dinosaurs"),
    "dollhouse": ("delightedly peeking into", "a charming painted wooden dollhouse"),
    "drawing supplies": ("happily sketching with colored pencils beside", "a sketchbook and colored drawing supplies"),
    "drone": ("excitedly holding a remote controller while flying", "a cute miniature quadcopter drone"),
    "drum": ("joyfully tapping drumsticks on", "a bright red-and-gold toy drum"),
    "easel": ("proudly painting a colorful canvas on", "a wooden artist easel"),
    "fabric": ("playfully tangled in", "colorful folded rolls of patterned fabric cloth"),
    "fairy wand": ("happily waving", "a sparkling star-tipped fairy wand"),
    "filament": ("curiously pawing at", "colorful spools of 3D printer filament"),
    "fishing guide": ("curiously studying an illustrated fish chart in", "an open illustrated fishing guidebook beside a bobber"),
    "fishing rod": ("cheerfully holding", "a wooden fishing rod with a dangling red-and-white bobber"),
    "flashlight": ("curiously shining a bright yellow beam from", "a chunky handheld flashlight"),
    "gaming console": ("excitedly holding a game controller beside", "a colorful handheld gaming console"),
    "guitar": ("joyfully strumming", "a cute wooden acoustic guitar"),
    "headphones": ("happily grooving to music while wearing", "big colorful over-ear headphones"),
    "horse toys": ("playfully galloping alongside", "cute miniature toy horses"),
    "hula hoop": ("playfully spinning", "a bright striped hula hoop around its waist"),
    "ice skates": ("gracefully gliding while wearing", "shiny white ice skates"),
    "jewelry making kit": ("happily crafting sparkling bracelets from", "a colorful jewelry making kit box with beads and clasps"),
    "jump rope": ("joyfully hopping in mid-air with", "a colorful jump rope"),
    "karaoke machine": ("enthusiastically singing into a microphone beside", "a colorful portable karaoke machine speaker"),
    "kite": ("joyfully running while holding the string of", "a bright diamond kite with a ribbon tail"),
    "lego set": ("excitedly snapping together", "colorful interlocking toy building bricks from a Lego set"),
    "magic kit": ("playfully wearing a magician top hat and waving a wand over", "a magic kit with colorful scarves and cards"),
    "microphone": ("joyfully singing into", "a shiny silver handheld microphone"),
    "microscope": ("curiously peering into", "a shiny science microscope"),
    "model cars": ("excitedly racing", "brightly painted miniature model cars"),
    "music player": ("happily bobbing its head beside", "a cute portable music player with floating musical notes"),
    "musical instruments": ("joyfully playing surrounded by", "a little guitar, tambourine, and xylophone musical instruments"),
    "nature guide": ("curiously holding a magnifying glass over", "an open illustrated nature guidebook with leaves and butterflies"),
    "paint set": ("happily holding a paintbrush beside", "a bright watercolor paint set palette"),
    "patterns": ("curiously spreading out", "colorful paper sewing patterns with a pincushion and ribbon"),
    "photo album": ("fondly flipping through", "an open hardcover photo album with framed snapshots"),
    "planetarium": ("gazing in wonder at glowing stars projected by", "a starry dome tabletop planetarium"),
    "plush reindeer": ("warmly hugging", "a cute soft brown plush reindeer toy"),
    "princess dress": ("proudly posing in", "a sparkling pastel princess dress"),
    "puzzle": ("concentrating happily while placing a piece into", "a colorful jigsaw puzzle"),
    "puzzles": ("concentrating happily while placing pieces into", "colorful jigsaw puzzles"),
    "rc helicopter": ("excitedly steering with a remote controller", "a bright miniature remote-control helicopter"),
    "reading lamp": ("cozily sitting under the warm glow of", "a cute desk reading lamp"),
    "recipe book": ("wearing a tiny apron while flipping through", "an open illustrated recipe book beside a wooden spoon"),
    "remote control car": ("excitedly steering with a handheld controller", "a bright red remote control toy car"),
    "riding boots": ("proudly standing beside and stepping into", "shiny brown leather riding boots"),
    "robot kit": ("curiously assembling", "a cute friendly toy robot kit with gears"),
    "robots": ("playfully high-fiving", "cute colorful toy robots"),
    "roller skates": ("cheerfully rolling along while wearing", "colorful four-wheel roller skates"),
    "science experiments": ("wearing cute safety goggles beside", "bubbling colorful science experiment flasks and test tubes"),
    "science kit": ("wearing cute safety goggles beside", "a colorful science kit with test tubes and magnifying glass"),
    "scrapbook": ("happily decorating with stickers", "an open colorful craft scrapbook"),
    "sewing kit": ("curiously sitting beside", "a tidy sewing kit box with colorful thread spools and buttons"),
    "sleeping bag": ("cozily peeking out from inside", "a warm quilted camping sleeping bag"),
    "sled": ("joyfully zooming along on", "a classic wooden snow sled"),
    "soccer ball": ("playfully kicking", "a classic black-and-white soccer ball"),
    "speakers": ("happily dancing beside", "a pair of colorful booming stereo speakers"),
    "sports equipment": ("playfully posing with", "a soccer ball, tennis racket, and colorful sports equipment"),
    "stable playset": ("happily playing beside", "a charming miniature wooden horse stable playset"),
    "star chart": ("curiously unrolling and gazing at", "a deep-blue starry constellation star chart map"),
    "storybook": ("cozily sitting open-eyed with", "an open illustrated hardcover storybook"),
    "stuffed fox": ("affectionately hugging", "a cute orange stuffed plush fox toy"),
    "superhero action figures": ("playfully striking a heroic cape pose beside", "colorful superhero action figures"),
    "tackle box": ("curiously peeking into", "an open green fishing tackle box with colorful bobbers and lures"),
    "tea set": ("politely pouring tea with", "a charming pastel porcelain toy tea set"),
    "tech gadgets": ("curiously tapping buttons on", "a colorful smartwatch, mini tablet, and neat tech gadgets"),
    "telescope": ("happily peering through", "a shiny brass telescope on a tripod"),
    "tent": ("cheerfully peeking out from the doorway of", "a cozy colorful camping tent"),
    "tiara": ("proudly wearing", "a sparkling jeweled princess tiara crown"),
    "toy kitchen": ("cheerfully stirring a pot at", "a cute pastel wooden toy kitchen"),
    "tracks": ("happily playing with a little locomotive on", "curved wooden toy train tracks"),
    "train set": ("joyfully watching a locomotive chug along", "a colorful toy train set on circular tracks"),
    "trampoline": ("joyfully bouncing high in mid-air on", "a round backyard trampoline"),
    "unicorns": ("affectionately hugging", "a cute pastel plush toy unicorn with a rainbow mane"),
    "video games": ("excitedly holding a game controller beside", "a bright handheld video game screen"),
    "wooden train set": ("joyfully pushing a painted locomotive along", "a classic wooden train set"),
}


def normalize_item(raw: str) -> str:
    """Lowercase and strip leading indefinite article."""
    cleaned = raw.strip().lower()
    return re.sub(r"^(a|an)\s+", "", cleaned)


def featured_gift(order: dict[str, str]) -> tuple[str, str, str]:
    """Return (raw_primary_item, action_phrase, visual_item) for one order."""
    primary_raw = order["wishlist"].split(",")[0].strip()
    key = normalize_item(primary_raw)
    if key not in GIFT_SCENES:
        raise KeyError(f"Unmapped wishlist item {primary_raw!r} (key={key!r}) in order {order['id']}")
    action, visual = GIFT_SCENES[key]
    return primary_raw, action, visual


def format_wishlist_phrase(wishlist: str) -> str:
    """Make the raw wishlist read naturally inside a sentence."""
    parts = [p.strip() for p in wishlist.split(",") if p.strip()]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def build_prompt(order: dict[str, str]) -> str:
    """Build a consistent Homework-1-style orange tabby kitten sticker prompt."""
    _, action, visual = featured_gift(order)
    return f"Die-cut kawaii chibi sticker of {CHARACTER}, {action} {visual}, {STYLE}."


def sticker_brief(order: dict[str, str]) -> str:
    """Build the matching Gemma 3 27B judge brief for one Homework 3 sticker."""
    primary_raw, _, visual = featured_gift(order)
    return (
        f"Die-cut kawaii kitten sticker illustration: {order['prompt']}\n"
        f"Must show: a cute orange tabby kitten with a red collar and gold bell, "
        f"and the featured gift: {visual} ({primary_raw}).\n"
        "Must not show: real human people, text, letters, signatures, logos, or brand names."
    )


def prepare_csv(source: Path, dest: Path) -> list[dict[str, str]]:
    """Read source 200-order CSV and write the prepared 7-column worker CSV."""
    with source.open(newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    prepared: list[dict[str, str]] = []
    for row in raw_rows:
        phrase = format_wishlist_phrase(row["wishlist"])
        prepared.append(
            {
                "id": row["id"].strip(),
                "name": row["name"].strip(),
                "age": row["age"].strip(),
                "wishlist": row["wishlist"].strip(),
                "wish": (
                    f"Dear {row['name'].strip()}, at {row['age'].strip()} you have wonderful ideas! "
                    f"Our little orange tabby kitten made a special sticker celebrating your wish for {phrase}."
                ),
                "greeting": (
                    f"Hi {row['name'].strip()}! Here is your personalized orange tabby kitten sticker for {phrase}!"
                ),
                "prompt": build_prompt(row),
            }
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "name", "age", "wishlist", "wish", "greeting", "prompt"]
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prepared)
    return prepared


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2] / "production-ai-agents-for-media-generation"
    src = repo_root / "examples" / "mediafactory" / "data" / "kids.csv"
    out = Path(__file__).resolve().parent / "kids_hw3.csv"
    rows = prepare_csv(src, out)
    print(f"Wrote {len(rows)} prepared orders to {out} ({out.stat().st_size:,} bytes)")
