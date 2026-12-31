"""Comprehensive database of all 195 sovereign country flags.

Covers all 193 United Nations member states plus Vatican City (Holy See) and
the State of Palestine. Integrates with `pycountry` for ISO 3166-1 metadata
and provides structured visual characteristics used for CLIP zero-shot prompt
ensembling, user-facing explanations, and visually similar flag warnings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import pycountry


@dataclass(frozen=True)
class CountryFlagRecord:
    """Structured visual and ISO metadata for a sovereign country's flag."""

    code: str
    name: str
    colors: tuple[str, ...]
    pattern: str
    stripes: str
    symbols: str
    emblems: str
    stars: str
    aspect_hint: str
    description: str
    distinguishing_features: str
    similar_flags: tuple[str, ...] = ()
    region: str = ""
    iso_alpha3: str = ""
    iso_numeric: str = ""
    official_name: str = ""

    def to_public_dict(self) -> Dict[str, Any]:
        """Serialize record into JSON-friendly metadata."""
        return {
            "code": self.code,
            "name": self.name,
            "iso_alpha3": self.iso_alpha3,
            "official_name": self.official_name,
            "region": self.region,
            "colors": list(self.colors),
            "pattern": self.pattern,
            "stripes": self.stripes,
            "symbols": self.symbols,
            "emblems": self.emblems,
            "stars": self.stars,
            "aspect_hint": self.aspect_hint,
            "description": self.description,
            "distinguishing_features": self.distinguishing_features,
            "similar_flags": list(self.similar_flags),
        }


def _c(
    code: str,
    name: str,
    colors: List[str],
    pattern: str,
    stripes: str,
    symbols: str,
    emblems: str,
    stars: str,
    aspect_hint: str,
    description: str,
    distinguishing_features: str,
    similar_flags: Optional[List[str]] = None,
    region: str = "",
) -> Dict[str, Any]:
    return {
        "code": code,
        "name": name,
        "colors": tuple(colors),
        "pattern": pattern,
        "stripes": stripes,
        "symbols": symbols,
        "emblems": emblems,
        "stars": stars,
        "aspect_hint": aspect_hint,
        "description": description,
        "distinguishing_features": distinguishing_features,
        "similar_flags": tuple(similar_flags or []),
        "region": region,
    }


_RAW_COUNTRIES: List[Dict[str, Any]] = [
    # --- A (11) ---
    _c(
        "AF", "Afghanistan", ["black", "red", "green", "white"],
        "vertical tricolor with central emblem", "3 vertical bands (black, red, green)",
        "white national emblem in center", "white mosque and wheat wreath emblem", "none", "3:2",
        "Vertical black, red, and green bands with a white central national emblem depicting a mosque flanked by wheat.",
        "Black-red-green vertical tricolor with centered white mosque emblem.",
        ["Kenya", "Malawi", "Libya"], "Asia"
    ),
    _c(
        "AL", "Albania", ["red", "black"],
        "crimson field with central black emblem", "none",
        "black double-headed eagle", "centered black double-headed eagle", "none", "7:5",
        "Vibrant red field displaying a bold black double-headed eagle centered on the flag.",
        "Only national flag with a large black double-headed eagle directly on a solid red field.",
        ["Montenegro", "Morocco"], "Europe"
    ),
    _c(
        "DZ", "Algeria", ["green", "white", "red"],
        "vertical bicolor with central crescent and star", "2 equal vertical halves (green hoist, white fly)",
        "red crescent and five-pointed star", "none", "1 red five-pointed star inside crescent", "3:2",
        "Equal vertical halves of green and white charged in the center with a red crescent moon and five-pointed star.",
        "Half green, half white vertical split with red crescent and star straddling the boundary.",
        ["Pakistan", "Tunisia", "Turkey"], "Africa"
    ),
    _c(
        "AD", "Andorra", ["blue", "yellow", "red"],
        "vertical tricolor with coat of arms", "3 vertical bands (blue, yellow, red)",
        "central ornate coat of arms", "quartered shield with bishop miter, cows, and red-yellow stripes", "none", "10:7",
        "Vertical blue, yellow, and red tricolor featuring the national coat of arms centered on the yellow stripe.",
        "Blue-yellow-red vertical tricolor distinguished from Romania and Chad by its central coat of arms.",
        ["Moldova", "Romania", "Chad"], "Europe"
    ),
    _c(
        "AO", "Angola", ["red", "black", "yellow"],
        "horizontal bicolor with central emblem", "2 horizontal bands (red top, black bottom)",
        "yellow half-gear, machete, and star", "yellow cogwheel crossed by machete and star", "1 yellow five-pointed star", "3:2",
        "Two equal horizontal bands of red over black with a yellow emblem of a half-cogwheel, machete, and star in the center.",
        "Red over black horizontal split with a distinctive yellow machete and cogwheel emblem.",
        ["Papua New Guinea", "Albania"], "Africa"
    ),
    _c(
        "AG", "Antigua and Barbuda", ["red", "black", "blue", "white", "yellow"],
        "inverted triangle over horizontal bands", "black, blue, and white bands inside centered V",
        "rising golden sun", "rising half-sun with 7 visible rays", "none", "3:2",
        "Red outer triangles framing a centered inverted triangle of black over light blue over white with a rising golden sun.",
        "Distinctive red side triangles creating a V shape around black-blue-white stripes and a rising yellow sun.",
        ["Seychelles", "Saint Kitts and Nevis"], "North America"
    ),
    _c(
        "AR", "Argentina", ["light blue", "white", "yellow"],
        "horizontal triband with central sun", "3 horizontal bands (light blue, white, light blue)",
        "golden Sun of May with human face", "golden sun with 32 straight and wavy rays", "none", "8:5",
        "Three equal horizontal stripes of sky blue, white, and sky blue with the golden Sun of May in the center.",
        "Sky-blue and white stripes with a golden sun bearing a face, unlike Uruguay's multi-stripe canton.",
        ["Uruguay", "Honduras", "Nicaragua", "El Salvador"], "South America"
    ),
    _c(
        "AM", "Armenia", ["red", "blue", "orange"],
        "horizontal tricolor", "3 equal horizontal bands (red top, blue middle, orange bottom)",
        "none", "none", "none", "2:1",
        "Three equal horizontal bands of red on top, blue in the middle, and warm apricot orange on the bottom.",
        "Horizontal red-blue-orange without emblems; bottom band is orange rather than Colombia's top yellow.",
        ["Colombia", "Ecuador", "Venezuela"], "Asia"
    ),
    _c(
        "AU", "Australia", ["blue", "red", "white"],
        "British blue ensign with stars", "none (Union Jack in upper-left canton)",
        "Union Jack canton and white stars", "none", "1 large 7-pointed Commonwealth Star + 5 Southern Cross stars", "2:1",
        "Dark blue field with the Union Jack in the upper-left canton, a large 7-pointed white star below it, and the 5-star Southern Cross on the right.",
        "White 7-pointed Commonwealth Star under the Union Jack and white 5-star Southern Cross including a small 5-pointed star (unlike New Zealand's red stars).",
        ["New Zealand", "Tuvalu", "Fiji", "United Kingdom"], "Oceania"
    ),
    _c(
        "AT", "Austria", ["red", "white"],
        "horizontal triband", "3 equal horizontal bands (red, white, red)",
        "none", "none", "none", "3:2",
        "Three equal horizontal bands of red, white, and red.",
        "Equal-width red-white-red bands, unlike Latvia's darker maroon flag with a narrow central white stripe.",
        ["Latvia", "Peru", "Lebanon"], "Europe"
    ),
    _c(
        "AZ", "Azerbaijan", ["blue", "red", "green", "white"],
        "horizontal tricolor with crescent and star", "3 equal horizontal bands (light blue, red, green)",
        "white crescent and 8-pointed star", "none", "1 white eight-pointed star", "2:1",
        "Horizontal bands of bright blue, red, and green with a white crescent and eight-pointed star centered on the red band.",
        "Blue-red-green horizontal stripes with white crescent and 8-pointed star.",
        ["Turkey", "Uzbekistan", "Libya"], "Asia"
    ),

    # --- B (17) ---
    _c(
        "BS", "Bahamas", ["aquamarine blue", "yellow", "black"],
        "horizontal triband with hoist triangle", "3 horizontal bands (aquamarine, yellow, aquamarine)",
        "black equilateral triangle at hoist", "none", "none", "2:1",
        "Black triangle pointing right from the hoist over three horizontal stripes of aquamarine blue, yellow, and aquamarine blue.",
        "Bright aquamarine blue and yellow stripes with a solid black hoist triangle.",
        ["Barbados", "Saint Lucia", "Palau"], "North America"
    ),
    _c(
        "BH", "Bahrain", ["red", "white"],
        "vertical bicolor with serrated edge", "white hoist band separated from red field by 5 triangles",
        "five-point white serrated zigzag", "none", "none", "5:3",
        "Bright red field with a white hoist band divided by a zigzag line forming five white triangles pointing right.",
        "Bright scarlet red with exactly 5 crisp white zigzag points, unlike Qatar's maroon 9-point serrated edge.",
        ["Qatar", "Indonesia", "Poland"], "Asia"
    ),
    _c(
        "BD", "Bangladesh", ["dark green", "red"],
        "solid field with off-center disc", "none",
        "red sun disc slightly toward hoist", "none", "none", "5:3",
        "Deep bottle-green field bearing a large red circular disc slightly offset toward the hoist side.",
        "Red disc on dark green background; shares disc motif with Japan and Palau but uses dark green and red.",
        ["Japan", "Palau", "Laos"], "Asia"
    ),
    _c(
        "BB", "Barbados", ["ultramarine blue", "gold yellow", "black"],
        "vertical triband with central emblem", "3 equal vertical bands (blue, gold, blue)",
        "black broken trident head", "centered black three-pronged trident head", "none", "3:2",
        "Two vertical ultramarine blue bands flanking a central golden yellow band charged with a black broken trident head.",
        "Blue-gold-blue vertical stripes with a black trident head in the center.",
        ["Bahamas", "Saint Vincent and the Grenadines"], "North America"
    ),
    _c(
        "BY", "Belarus", ["red", "green", "white"],
        "horizontal bicolor with hoist ornament", "2 horizontal bands (wide red top, narrower green bottom)",
        "red-on-white traditional woven pattern along hoist", "Belarusian geometric ornament band on left", "none", "2:1",
        "Wide red upper band and narrower green lower band with a vertical white-and-red traditional woven pattern along the hoist.",
        "Red over green horizontal split with an ornate vertical diamond-patterned stripe at the left edge.",
        ["Madagascar", "Bulgaria", "Oman"], "Europe"
    ),
    _c(
        "BE", "Belgium", ["black", "yellow", "red"],
        "vertical tricolor", "3 equal vertical bands (black hoist, yellow middle, red fly)",
        "none", "none", "none", "15:13",
        "Square-proportioned vertical tricolor of black at the hoist, yellow in the center, and red at the fly.",
        "Vertical black-yellow-red bands, unlike Germany's horizontal black-red-gold bands.",
        ["Germany", "Romania", "Chad"], "Europe"
    ),
    _c(
        "BZ", "Belize", ["royal blue", "red", "white"],
        "horizontal bordered field with coat of arms", "narrow red top and bottom strips framing wide royal blue field",
        "large white central disc with coat of arms", "50-leaf mahogany wreath encircling tools, ship, and two men", "none", "5:3",
        "Royal blue field bordered on top and bottom by thin red stripes, featuring a large white central disc containing the coat of arms.",
        "Blue flag with thin top/bottom red borders and a detailed coat of arms inside a green leaf ring.",
        ["Nicaragua", "El Salvador", "Guatemala"], "North America"
    ),
    _c(
        "BJ", "Benin", ["green", "yellow", "red"],
        "vertical hoist band with horizontal fly bands", "1 green vertical band on left; 2 horizontal bands (yellow top, red bottom) on right",
        "none", "none", "none", "3:2",
        "Vertical green band on the hoist side beside two equal horizontal bands of yellow over red.",
        "Pan-African green hoist bar with yellow top and red bottom on right, unlike Madagascar's white hoist bar.",
        ["Madagascar", "Guinea-Bissau", "Mali", "Ghana"], "Africa"
    ),
    _c(
        "BT", "Bhutan", ["yellow", "orange", "white"],
        "diagonal split with central dragon", "diagonal division from lower hoist to upper fly (yellow top-left, orange bottom-right)",
        "white Druk thunder dragon", "white wingless dragon holding jewels along diagonal", "none", "3:2",
        "Diagonally divided yellow over orange-red field featuring a large white serpent-like dragon holding jewels.",
        "Diagonal yellow-orange field with a white Chinese-style dragon across the center.",
        ["Wales", "Sri Lanka", "Timor-Leste"], "Asia"
    ),
    _c(
        "BO", "Bolivia", ["red", "yellow", "green"],
        "horizontal tricolor (state variant has emblem)", "3 equal horizontal bands (red, yellow, green)",
        "optional central coat of arms", "oval coat of arms with Andean peaks, condor, and flags", "none", "22:15",
        "Three equal horizontal bands of red, yellow, and green, often bearing the national coat of arms in the middle.",
        "Horizontal red-yellow-green stripes (red on top), unlike Ghana (which has a black star) or Lithuania (yellow-green-red).",
        ["Ghana", "Guinea", "Lithuania", "Ethiopia"], "South America"
    ),
    _c(
        "BA", "Bosnia and Herzegovina", ["dark blue", "yellow", "white"],
        "solid field with right yellow triangle and diagonal stars", "none",
        "yellow right triangle and diagonal line of white stars", "none", "diagonal row of 7 full + 2 half white 5-pointed stars", "2:1",
        "Deep blue flag containing a large yellow right-angled triangle near the center-right bordered along its hypotenuse by white five-pointed stars.",
        "Blue field with an inverted yellow triangle and diagonal line of white stars.",
        ["Kosovo", "European Union", "Nauru"], "Europe"
    ),
    _c(
        "BW", "Botswana", ["light blue", "black", "white"],
        "horizontal fimbriated triband", "light blue top and bottom with black center band edged in white",
        "none", "none", "none", "3:2",
        "Sky blue field crossed horizontally across the middle by a black stripe edged on top and bottom by thin white stripes.",
        "Light blue field with a central white-edged black horizontal stripe.",
        ["Estonia", "Argentina", "Namibia"], "Africa"
    ),
    _c(
        "BR", "Brazil", ["green", "yellow", "blue", "white"],
        "green field with yellow diamond and blue starry globe", "none",
        "yellow diamond and blue celestial sphere with white banner", "blue starry globe crossed by white motto band", "27 white stars in the blue globe", "10:7",
        "Green field containing a large centered yellow diamond enclosing a blue starry globe crossed by a white curved band.",
        "Iconic green rectangle, large yellow diamond, and starry blue globe with white motto ribbon.",
        ["Jamaica", "Guyana", "Suriname"], "South America"
    ),
    _c(
        "BN", "Brunei", ["yellow", "white", "black", "red"],
        "yellow field with diagonal stripes and red crest", "diagonal white over black bands from upper hoist to lower fly",
        "red national emblem", "red crescent, parasol, wings, and hands emblem", "none", "2:1",
        "Bright yellow field crossed diagonally by a white and a black stripe with a red crescent-and-parasol emblem centered over them.",
        "Yellow background with black-and-white diagonal sash and central red Arabic-script emblem.",
        ["Bhutan", "Papua New Guinea", "Trinidad and Tobago"], "Asia"
    ),
    _c(
        "BG", "Bulgaria", ["white", "green", "red"],
        "horizontal tricolor", "3 equal horizontal bands (white top, green middle, red bottom)",
        "none", "none", "none", "5:3",
        "Three equal horizontal bands of white on top, green in the center, and red on the bottom.",
        "Horizontal white-green-red stripes (white-green-red top to bottom), unlike Hungary's red-white-green or Italy's vertical stripes.",
        ["Hungary", "Italy", "Russia", "Iran"], "Europe"
    ),
    _c(
        "BF", "Burkina Faso", ["red", "green", "yellow"],
        "horizontal bicolor with central star", "2 equal horizontal bands (red top, green bottom)",
        "yellow five-pointed star", "none", "1 centered yellow five-pointed star", "3:2",
        "Two horizontal bands of red over green with a five-pointed yellow star centered over the dividing line.",
        "Red top, green bottom with a yellow star in the middle, unlike Vietnam's all-red field or Cameroon's vertical bands.",
        ["Cameroon", "Senegal", "Vietnam", "Morocco"], "Africa"
    ),
    _c(
        "BI", "Burundi", ["red", "green", "white"],
        "white diagonal saltire dividing red and green triangles", "white X-shaped saltire dividing top/bottom red and left/right green",
        "white central disc with three red green-edged stars", "none", "3 red six-pointed stars edged in green inside central white disc", "5:3",
        "White X-shaped saltire dividing red top and bottom triangles from green left and right triangles, with three red stars in a central white disc.",
        "White X saltire with red top/bottom, green sides, and 3 stars inside a center circle.",
        ["Jamaica", "Grenada", "Saint Kitts and Nevis"], "Africa"
    ),

    # --- C (17) ---
    _c(
        "CV", "Cabo Verde", ["blue", "white", "red", "yellow"],
        "blue field with lower offset horizontal band and star circle", "blue field with horizontal white-red-white stripe in lower half",
        "circle of 10 yellow stars", "none", "10 yellow five-pointed stars in a ring", "5:3",
        "Deep blue field with a horizontal white-red-white band across the lower half and a ring of ten yellow stars on the hoist side.",
        "Dark blue field with thin white-red-white horizontal stripe near bottom and ring of 10 golden stars.",
        ["Bosnia and Herzegovina", "Tuvalu", "Micronesia"], "Africa"
    ),
    _c(
        "KH", "Cambodia", ["blue", "red", "white"],
        "horizontal triband with central temple", "3 horizontal bands (blue, wide red center, blue)",
        "white Angkor Wat temple silhouette", "white three-towered Angkor Wat temple", "none", "3:2",
        "Blue top and bottom bands framing a wider central red band displaying a white illustration of Angkor Wat.",
        "Blue-red-blue horizontal bands with a detailed white three-towered temple centered on red.",
        ["Laos", "Thailand", "Belize"], "Asia"
    ),
    _c(
        "CM", "Cameroon", ["green", "red", "yellow"],
        "vertical tricolor with central star", "3 equal vertical bands (green, red, yellow)",
        "yellow five-pointed star", "none", "1 yellow five-pointed star in center", "3:2",
        "Vertical bands of green, red, and yellow with a five-pointed yellow star centered on the red stripe.",
        "Vertical green-red-yellow with yellow star in the middle, unlike Senegal's green star on yellow.",
        ["Senegal", "Guinea", "Mali", "Ghana"], "Africa"
    ),
    _c(
        "CA", "Canada", ["red", "white"],
        "vertical Canadian pale with central leaf", "3 vertical bands (narrow red, wide square white center, narrow red)",
        "red 11-pointed maple leaf", "red stylized maple leaf centered on white square", "none", "2:1",
        "Red vertical bars flanking a square white center bearing a stylized eleven-pointed red maple leaf.",
        "Red-white-red vertical bars with a distinctive red maple leaf in the center.",
        ["Peru", "Austria", "Lebanon"], "North America"
    ),
    _c(
        "CF", "Central African Republic", ["blue", "white", "green", "yellow", "red"],
        "four horizontal bands crossed by central vertical red bar", "4 horizontal stripes (blue, white, green, yellow) crossed vertically by red center band",
        "yellow five-pointed star in upper-left", "none", "1 yellow star in upper-left blue canton", "5:3",
        "Four horizontal bands of blue, white, green, and yellow crossed down the middle by a vertical red stripe, with a yellow star at upper left.",
        "Unique layout combining four horizontal stripes (blue, white, green, yellow) with a vertical red center bar.",
        ["Mauritius", "Seychelles", "South Africa"], "Africa"
    ),
    _c(
        "TD", "Chad", ["dark blue", "yellow", "red"],
        "vertical tricolor", "3 equal vertical bands (dark indigo blue, yellow, red)",
        "none", "none", "none", "3:2",
        "Three equal vertical bands of dark indigo blue at the hoist, golden yellow in the center, and crimson red at the fly.",
        "Identical vertical stripe pattern to Romania, typically using a darker navy/indigo blue shade.",
        ["Romania", "Andorra", "Moldova"], "Africa"
    ),
    _c(
        "CL", "Chile", ["white", "red", "blue"],
        "horizontal bicolor with blue canton and star", "2 horizontal bands (white top, red bottom) with blue square canton",
        "white five-pointed star in canton", "none", "1 centered white five-pointed star in blue square", "3:2",
        "Horizontal white top stripe and red bottom stripe, with a blue square in the upper-left corner containing a single white five-pointed star.",
        "Blue square canton with a single large white star and two wide bands (white over red), unlike the multi-striped US or Liberia flags.",
        ["United States", "Liberia", "Cuba", "Czechia"], "South America"
    ),
    _c(
        "CN", "China", ["red", "yellow"],
        "solid field with canton stars", "none",
        "five yellow stars in upper-left canton", "none", "1 large yellow star + 4 smaller yellow stars forming an arc", "3:2",
        "Bright red field featuring one large five-pointed yellow star and four smaller yellow stars arranged in a semicircle in the upper-left corner.",
        "Red field with 5 yellow stars in upper-left (1 big, 4 small curved arc), unlike Vietnam's single centered star.",
        ["Vietnam", "Soviet Union", "Morocco", "Turkey"], "Asia"
    ),
    _c(
        "CO", "Colombia", ["yellow", "blue", "red"],
        "horizontal tricolor with double-width top band", "3 horizontal bands (double-width yellow top, blue middle, red bottom)",
        "none", "none", "none", "3:2",
        "Horizontal yellow, blue, and red bands where the top yellow stripe takes up half the flag's height.",
        "Double-width top yellow stripe over narrower blue and red stripes, without the coat of arms of Ecuador or stars of Venezuela.",
        ["Ecuador", "Venezuela", "Armenia"], "South America"
    ),
    _c(
        "KM", "Comoros", ["yellow", "white", "red", "blue", "green"],
        "four horizontal stripes with hoist triangle", "4 equal horizontal bands (yellow, white, red, blue)",
        "green hoist triangle with white crescent and 4 stars", "none", "4 white five-pointed stars stacked vertically beside crescent", "5:3",
        "Four horizontal stripes of yellow, white, red, and blue overlapped by a green triangle at the hoist containing a white crescent and four white stars.",
        "Green triangle with white crescent and four vertical white stars over four rainbow-like horizontal stripes.",
        ["Mozambique", "Djibouti", "Central African Republic"], "Africa"
    ),
    _c(
        "CG", "Republic of the Congo", ["green", "yellow", "red"],
        "diagonal tricolor", "diagonal yellow band from lower hoist to upper fly separating green upper-left and red lower-right",
        "none", "none", "none", "3:2",
        "Diagonal yellow band running from the lower-left corner to the upper-right corner, dividing a green upper-left triangle from a red lower-right triangle.",
        "Diagonal green-yellow-red bands without stars, unlike DR Congo's blue field with yellow star.",
        ["Democratic Republic of the Congo", "Tanzania", "Namibia"], "Africa"
    ),
    _c(
        "CD", "Democratic Republic of the Congo", ["sky blue", "yellow", "red"],
        "diagonal stripe with canton star", "sky blue field crossed diagonally by yellow-bordered red band",
        "yellow five-pointed star in upper-left", "none", "1 yellow five-pointed star in upper-left", "4:3",
        "Sky blue background crossed diagonally from lower left to upper right by a red stripe edged in yellow, with a yellow star at upper left.",
        "Sky-blue field with yellow-edged red diagonal band and single yellow upper-left star.",
        ["Tanzania", "Namibia", "Solomon Islands", "Republic of the Congo"], "Africa"
    ),
    _c(
        "CR", "Costa Rica", ["blue", "white", "red"],
        "five horizontal bands", "5 horizontal bands (blue, white, wide double red center, white, blue)",
        "none (civil flag) or small oval coat of arms on red (state)", "optional small coat of arms offset toward hoist", "none", "5:3",
        "Five horizontal stripes arranged blue, white, double-width red in the center, white, and blue.",
        "Red in the middle flanked by white and outer blue stripes — exact inverse color placement of Thailand's flag.",
        ["Thailand", "North Korea", "Netherlands", "Luxembourg"], "North America"
    ),
    _c(
        "HR", "Croatia", ["red", "white", "blue"],
        "horizontal tricolor with checkerboard coat of arms", "3 equal horizontal bands (red, white, blue)",
        "red-and-white checkerboard shield crowned by 5 regional shields", "checkered shield topped by 5 historic crests", "none", "2:1",
        "Horizontal red, white, and blue tricolor charged in the center with a red-and-white checkerboard shield topped by a five-part crown.",
        "Red-white-blue horizontal stripes distinguished by its prominent red-and-white checkered coat of arms.",
        ["Netherlands", "Paraguay", "Serbia", "Slovakia", "Slovenia"], "Europe"
    ),
    _c(
        "CU", "Cuba", ["blue", "white", "red"],
        "five stripes with red hoist triangle and star", "5 alternating blue and white horizontal stripes",
        "red equilateral triangle at hoist with white star", "none", "1 centered white five-pointed star in red triangle", "2:1",
        "Five alternating blue and white horizontal stripes with a red triangle at the hoist bearing a white five-pointed star.",
        "Blue-white-blue-white-blue stripes with a RED hoist triangle and white star (inverse colors of Puerto Rico).",
        ["Chile", "Philippines", "Czechia", "Bahamas"], "North America"
    ),
    _c(
        "CY", "Cyprus", ["white", "copper orange", "olive green"],
        "white field with island map and olive branches", "none",
        "copper-orange island silhouette above crossed olive branches", "copper map of Cyprus with two green olive branches", "none", "3:2",
        "Plain white background displaying a copper-orange silhouette of the island of Cyprus above two crossed green olive branches.",
        "White flag showing an orange-brown map of Cyprus above green olive branches.",
        ["Kosovo", "South Korea", "Japan"], "Europe"
    ),
    _c(
        "CZ", "Czechia", ["white", "red", "blue"],
        "horizontal bicolor with blue hoist triangle", "2 horizontal bands (white top, red bottom) with blue wedge at hoist",
        "blue triangle pointing halfway across hoist", "none", "none", "3:2",
        "Horizontal white top band and red bottom band overlaid at the hoist by a blue isosceles triangle extending halfway across.",
        "White over red stripes with a solid blue hoist triangle and NO sun/stars (unlike the Philippines).",
        ["Philippines", "Poland", "Chile", "Djibouti"], "Europe"
    ),

    # --- D (4) ---
    _c(
        "DK", "Denmark", ["red", "white"],
        "off-center Nordic cross", "none (solid red field divided by white cross)",
        "white off-center Nordic cross", "none", "none", "37:28",
        "Red field crossed by an off-center white Nordic cross extending to all four edges, shifted toward the hoist.",
        "Solid red background with a full-width white Nordic cross (unlike Switzerland's centered short cross).",
        ["Switzerland", "Norway", "Austria", "Georgia"], "Europe"
    ),
    _c(
        "DJ", "Djibouti", ["light blue", "green", "white", "red"],
        "horizontal bicolor with white hoist triangle and red star", "2 equal horizontal bands (light blue top, green bottom)",
        "white equilateral triangle at hoist bearing red star", "none", "1 red five-pointed star inside white triangle", "3:2",
        "Light sky blue top half and green bottom half with a white triangle at the hoist containing a red five-pointed star.",
        "Sky-blue over green stripes with a white hoist triangle and centered red star.",
        ["Czechia", "Sudan", "Comoros", "Timor-Leste"], "Africa"
    ),
    _c(
        "DM", "Dominica", ["green", "yellow", "black", "white", "red", "purple"],
        "tri-color cross with central red disc and parrot", "horizontal and vertical 3-color crosses (yellow, black, white) on green field",
        "central red disc with Sisserou parrot and 10 stars", "purple-breasted green parrot perched on twig", "10 green stars outlined in yellow ringing the red disc", "2:1",
        "Green field divided by a yellow-black-white cross with a central red circle holding a purple-and-green parrot ringed by ten stars.",
        "Green field, triple-striped cross, central red circle with a purple parrot and 10 green stars.",
        ["Jamaica", "Grenada", "Saint Kitts and Nevis"], "North America"
    ),
    _c(
        "DO", "Dominican Republic", ["blue", "red", "white"],
        "quartered field with white cross and central emblem", "white cross dividing alternating blue and red quarters",
        "central coat of arms on white cross", "shield with Bible, cross, laurel, and palm branches", "none", "3:2",
        "Centered white cross separating alternating blue and red rectangles (blue top-left/bottom-right, red top-right/bottom-left) with a coat of arms in the center.",
        "White cross dividing alternating blue and red quarters with central shield (distinct from Panama's star quarters).",
        ["Panama", "Costa Rica", "Iceland", "Norway"], "North America"
    ),

    # --- E (8) ---
    _c(
        "EC", "Ecuador", ["yellow", "blue", "red"],
        "horizontal tricolor with double-width top band and coat of arms", "3 horizontal bands (wide yellow top, blue middle, red bottom)",
        "large central oval coat of arms topped by condor", "condor perched over oval shield with snow peak and ship", "none", "2:1",
        "Double-width yellow top stripe over blue and red stripes, centered with an ornate oval coat of arms crowned by an Andean condor.",
        "Same yellow-blue-red stripes as Colombia, distinguished by its large central condor coat of arms.",
        ["Colombia", "Venezuela"], "South America"
    ),
    _c(
        "EG", "Egypt", ["red", "white", "black", "gold"],
        "horizontal tricolor with central eagle", "3 equal horizontal bands (red, white, black)",
        "golden Eagle of Saladin", "golden eagle holding shield and scroll on center white stripe", "none", "3:2",
        "Horizontal bands of red, white, and black charged in the center of the white stripe with a golden eagle.",
        "Red-white-black horizontal tricolor with a golden eagle in the center (Iraq has green Arabic script; Syria has green/red stars; Yemen is plain).",
        ["Yemen", "Iraq", "Syria", "Sudan"], "Africa"
    ),
    _c(
        "SV", "El Salvador", ["blue", "white"],
        "horizontal triband with coat of arms", "3 equal horizontal bands (cobalt blue, white, cobalt blue)",
        "central coat of arms with triangle, rainbow, and flags", "golden triangle surrounded by 5 flags and laurel wreath", "none", "335:189",
        "Three equal horizontal stripes of cobalt blue, white, and cobalt blue with a detailed triangular coat of arms inside a laurel wreath in the center.",
        "Blue-white-blue stripes with a multi-flag triangular coat of arms (Nicaragua has a simpler blue-ringed triangle; Honduras has 5 blue stars).",
        ["Nicaragua", "Honduras", "Argentina", "Guatemala"], "North America"
    ),
    _c(
        "GQ", "Equatorial Guinea", ["green", "white", "red", "blue"],
        "horizontal tricolor with hoist triangle and coat of arms", "3 horizontal bands (green, white, red) with blue hoist triangle",
        "coat of arms on center white stripe", "shield with silk-cotton tree, six stars above, motto below", "6 yellow stars arcing above shield", "3:2",
        "Horizontal green, white, and red stripes with a blue triangle at the hoist and a white-band tree coat of arms topped by six stars.",
        "Green-white-red stripes with a blue hoist triangle and silk-cotton tree emblem.",
        ["Djibouti", "Sudan", "Madagascar"], "Africa"
    ),
    _c(
        "ER", "Eritrea", ["green", "red", "blue", "yellow"],
        "red hoist wedge dividing green and blue with golden wreath", "red triangle stretching from hoist to fly between green upper and blue lower triangles",
        "golden olive branch encircled by wreath", "golden 30-leaf olive wreath inside red triangle", "none", "2:1",
        "Red triangle pointing all the way from the hoist to the fly edge, separating a green upper triangle and sky-blue lower triangle, with a gold olive emblem.",
        "Full-width red wedge with golden olive wreath between green top and sky-blue bottom.",
        ["Timor-Leste", "Sudan", "Djibouti"], "Africa"
    ),
    _c(
        "EE", "Estonia", ["blue", "black", "white"],
        "horizontal tricolor", "3 equal horizontal bands (cornflower blue top, black middle, white bottom)",
        "none", "none", "none", "11:7",
        "Three equal horizontal bands of sky-cornflower blue on top, solid black in the middle, and pure white on the bottom.",
        "Clean horizontal blue-black-white stripes without any emblem.",
        ["Botswana", "Russia", "Finland"], "Europe"
    ),
    _c(
        "SZ", "Eswatini", ["blue", "yellow", "red", "black", "white"],
        "horizontal bands with central Nguni shield", "blue, yellow, wide crimson, yellow, blue horizontal stripes",
        "black-and-white Nguni oxhide shield with spears and tassels", "centered horizontal oval black-and-white shield and spears", "none", "3:2",
        "Crimson center band edged by yellow and blue bands, displaying a horizontal black-and-white Nguni shield and feathered spears.",
        "Blue-yellow-red-yellow-blue horizontal stripes with a bold horizontal black-and-white tribal shield.",
        ["Kenya", "Uganda", "Botswana"], "Africa"
    ),
    _c(
        "ET", "Ethiopia", ["green", "yellow", "red", "blue"],
        "horizontal tricolor with central blue disc emblem", "3 equal horizontal bands (green, yellow, red)",
        "blue disc bearing golden pentagram star and rays", "blue circle with yellow interlaced star and rays", "1 golden pentagram emblem", "2:1",
        "Horizontal green, yellow, and red stripes charged in the center with a light blue circle containing a golden five-pointed star with rays.",
        "Green-yellow-red horizontal stripes with a centered blue circle holding a gold pentagram.",
        ["Ghana", "Bolivia", "Cameroon", "Guinea"], "Africa"
    ),

    # --- F (3) ---
    _c(
        "FJ", "Fiji", ["light blue", "red", "white", "yellow"],
        "light blue British ensign with shield", "none (Union Jack in upper-left canton)",
        "Union Jack canton and white-topped coat of arms shield on fly", "shield with lion, dove, bananas, sugarcane, and coconut palm", "none", "2:1",
        "Bright sky-blue field with the Union Jack in the upper-left corner and a quartered Fijian shield on the right half.",
        "Light sky-blue British ensign with a shield on the right (unlike Tuvalu's stars or Australia's dark blue field).",
        ["Tuvalu", "Australia", "New Zealand", "United Kingdom"], "Oceania"
    ),
    _c(
        "FI", "Finland", ["white", "blue"],
        "off-center Nordic cross", "none (white field crossed by blue Nordic cross)",
        "deep blue off-center Nordic cross", "none", "none", "18:11",
        "Crisp white background bearing an off-center dark sky-blue Nordic cross reaching all four edges.",
        "White background with a solid blue Nordic cross (unlike Greece's stripes or Iceland's red-and-white cross).",
        ["Sweden", "Iceland", "Greece", "Denmark"], "Europe"
    ),
    _c(
        "FR", "France", ["blue", "white", "red"],
        "vertical tricolor", "3 equal vertical bands (dark blue hoist, white middle, red fly)",
        "none", "none", "none", "3:2",
        "Three equal vertical stripes of royal blue at the hoist, white in the center, and bright red at the fly.",
        "Vertical blue-white-red tricolor (unlike Netherlands' horizontal red-white-blue or Italy's green-white-red).",
        ["Netherlands", "Italy", "Russia", "Romania"], "Europe"
    ),

    # --- G (11) ---
    _c(
        "GA", "Gabon", ["green", "yellow", "blue"],
        "horizontal tricolor", "3 equal horizontal bands (green top, yellow middle, blue bottom)",
        "none", "none", "none", "4:3",
        "Three equal horizontal bands of emerald green on top, golden yellow in the middle, and royal blue on the bottom.",
        "Horizontal green-yellow-blue stripes (inverse top/bottom of Sierra Leone's green-white-blue).",
        ["Sierra Leone", "Rwanda", "Saint Vincent and the Grenadines"], "Africa"
    ),
    _c(
        "GM", "Gambia", ["red", "blue", "green", "white"],
        "horizontal fimbriated tricolor", "red top, narrower blue center edged in white, green bottom",
        "none", "none", "none", "3:2",
        "Horizontal red top stripe, narrow royal blue center stripe bordered by thin white strips, and green bottom stripe.",
        "Red-white-blue-white-green horizontal bands with no emblems.",
        ["Botswana", "Kenya", "Namibia"], "Africa"
    ),
    _c(
        "GE", "Georgia", ["white", "red"],
        "five-cross white flag", "none (white field divided by red cross)",
        "large red St. George cross with 4 small red Bolnisi crosses in quadrants", "4 small flared red crosses in each white quarter", "none", "3:2",
        "White field divided into four quarters by a bold red centered cross, with a smaller red flared cross centered in each white quadrant.",
        "White field with one large centered red cross plus four smaller red crosses in the corners.",
        ["England", "Switzerland", "Denmark", "Tonga"], "Asia"
    ),
    _c(
        "DE", "Germany", ["black", "red", "gold yellow"],
        "horizontal tricolor", "3 equal horizontal bands (black top, red middle, gold bottom)",
        "none", "none", "none", "5:3",
        "Three equal horizontal stripes of black on top, red in the middle, and golden yellow on the bottom.",
        "Horizontal black-red-gold stripes, unlike Belgium's vertical black-yellow-red.",
        ["Belgium", "Uganda", "Spain"], "Europe"
    ),
    _c(
        "GH", "Ghana", ["red", "gold yellow", "green", "black"],
        "horizontal tricolor with central star", "3 equal horizontal bands (red, yellow, green)",
        "black five-pointed star", "none", "1 centered black five-pointed star", "3:2",
        "Horizontal stripes of red, yellow, and green with a single five-pointed black star centered on the yellow band.",
        "Red-yellow-green horizontal tricolor distinguished by a centered black star.",
        ["Bolivia", "Ethiopia", "Senegal", "Cameroon"], "Africa"
    ),
    _c(
        "GR", "Greece", ["blue", "white"],
        "nine horizontal stripes with cross canton", "9 alternating blue and white horizontal stripes",
        "white cross on blue square canton", "none", "none", "3:2",
        "Nine alternating blue and white horizontal stripes with a blue square in the upper-left corner bearing a white centered cross.",
        "Nine blue-and-white stripes with a white cross in the upper-left square (distinct from Uruguay's sun canton).",
        ["Uruguay", "Finland", "Israel", "United States"], "Europe"
    ),
    _c(
        "GD", "Grenada", ["red", "yellow", "green"],
        "red-bordered triangles with central and border stars", "red border with 6 yellow stars; interior split into green left/right and yellow top/bottom triangles",
        "7 yellow stars and nutmeg pod on left green triangle", "golden-brown nutmeg pod on green triangle", "6 stars on red border + 1 central star in red disc", "5:3",
        "Red-bordered flag containing four triangles (yellow top and bottom, green left and right), seven yellow stars, and a nutmeg pod.",
        "Red border dotted with 6 yellow stars framing yellow/green triangles, a central starred disc, and nutmeg pod.",
        ["Jamaica", "Burundi", "Saint Kitts and Nevis"], "North America"
    ),
    _c(
        "GT", "Guatemala", ["sky blue", "white"],
        "vertical triband with central emblem", "3 equal vertical bands (sky blue, white, sky blue)",
        "quetzal bird, scroll, crossed rifles, and swords", "resplendent green quetzal perched over scroll inside laurel wreath", "none", "8:5",
        "Three equal vertical stripes of sky blue, white, and sky blue with a central coat of arms featuring a green quetzal bird and scroll.",
        "Vertical sky-blue/white/sky-blue stripes (unlike Nicaragua/El Salvador horizontal bands).",
        ["Argentina", "Nicaragua", "Honduras", "El Salvador"], "North America"
    ),
    _c(
        "GN", "Guinea", ["red", "yellow", "green"],
        "vertical tricolor", "3 equal vertical bands (red hoist, yellow middle, green fly)",
        "none", "none", "none", "3:2",
        "Three equal vertical bands of red at the hoist, yellow in the center, and green at the fly.",
        "Vertical red-yellow-green (red on the left), the exact reverse of Mali (green on the left).",
        ["Mali", "Senegal", "Cameroon", "Romania"], "Africa"
    ),
    _c(
        "GW", "Guinea-Bissau", ["red", "yellow", "green", "black"],
        "vertical hoist band with horizontal fly bands and star", "red vertical hoist band; horizontal yellow top and green bottom on fly",
        "black five-pointed star on red hoist band", "none", "1 black five-pointed star centered on red hoist band", "2:1",
        "Vertical red band on the hoist bearing a black five-pointed star, paired with yellow over green horizontal bands on the right.",
        "Red vertical hoist with black star beside yellow-over-green stripes (unlike Benin's green hoist without a star).",
        ["Benin", "Ghana", "Burkina Faso"], "Africa"
    ),
    _c(
        "GY", "Guyana", ["green", "gold yellow", "red", "black", "white"],
        "nested triangles (Golden Arrowhead)", "green field with white-bordered yellow triangle pointing to fly and overlapping black-bordered red hoist triangle",
        "none", "none", "none", "5:3",
        "Green field overlaid from the hoist by a long white-edged yellow triangle and a shorter black-edged red triangle nested at the hoist.",
        "Distinctive nested golden arrowhead and red hoist triangle on a green field.",
        ["South Africa", "Jamaica", "Mozambique", "Sudan"], "South America"
    ),

    # --- H (3) ---
    _c(
        "HT", "Haiti", ["blue", "red", "white", "green"],
        "horizontal bicolor with central white panel", "2 equal horizontal bands (royal blue top, red bottom)",
        "central white rectangle with coat of arms", "palm tree topped by Phrygian cap, cannons, and flags", "none", "5:3",
        "Horizontal royal blue top band and red bottom band with a white rectangle centered on the flag containing the Haitian coat of arms.",
        "Blue over red horizontal split with a centered white square coat of arms (unlike Liechtenstein's gold crown).",
        ["Liechtenstein", "Dominican Republic", "Russia"], "North America"
    ),
    _c(
        "HN", "Honduras", ["turquoise blue", "white"],
        "horizontal triband with five stars", "3 equal horizontal bands (turquoise blue, white, turquoise blue)",
        "5 blue five-pointed stars in X pattern", "none", "5 turquoise-blue five-pointed stars arranged in an H/X cluster", "2:1",
        "Horizontal turquoise-blue, white, and turquoise-blue stripes with five blue five-pointed stars arranged in an X pattern in the center.",
        "Blue-white-blue horizontal stripes with 5 blue stars in the center (no coat of arms).",
        ["Nicaragua", "El Salvador", "Argentina", "Guatemala"], "North America"
    ),
    _c(
        "HU", "Hungary", ["red", "white", "green"],
        "horizontal tricolor", "3 equal horizontal bands (red top, white middle, green bottom)",
        "none", "none", "none", "2:1",
        "Three equal horizontal stripes of red on top, white in the middle, and green on the bottom.",
        "Horizontal red-white-green stripes (red on top), unlike Bulgaria (white on top) or Italy (vertical stripes).",
        ["Bulgaria", "Italy", "Iran", "Tajikistan"], "Europe"
    ),

    # --- I (9) ---
    _c(
        "IS", "Iceland", ["blue", "white", "red"],
        "off-center fimbriated Nordic cross", "none (royal blue field with white-bordered red cross)",
        "white-edged red Nordic cross", "none", "none", "25:18",
        "Royal blue field bearing an off-center red Nordic cross outlined in white.",
        "Blue background with a red cross edged in white (inverse of Norway's red background with blue cross).",
        ["Norway", "Finland", "Sweden", "United Kingdom"], "Europe"
    ),
    _c(
        "IN", "India", ["saffron orange", "white", "green", "navy blue"],
        "horizontal tricolor with central wheel", "3 equal horizontal bands (deep saffron orange top, white middle, India green bottom)",
        "24-spoke navy blue Ashoka Chakra wheel", "navy blue 24-spoke Ashoka Chakra centered on white stripe", "none", "3:2",
        "Horizontal bands of saffron orange on top, white in the center, and green on the bottom, featuring a 24-spoke navy blue Ashoka Chakra wheel in the middle.",
        "Saffron-white-green horizontal bands with a detailed 24-spoke navy wheel (unlike Niger's solid orange circle or Ireland's vertical stripes).",
        ["Niger", "Ireland", "Ivory Coast"], "Asia"
    ),
    _c(
        "ID", "Indonesia", ["red", "white"],
        "horizontal bicolor", "2 equal horizontal bands (red top, white bottom)",
        "none", "none", "none", "3:2",
        "Two equal horizontal bands of bright red on top and white on the bottom.",
        "Wider 3:2 red-over-white horizontal bicolor (Monaco is taller 4:5; Poland has white on top and red on bottom).",
        ["Monaco", "Poland", "Singapore", "Austria"], "Asia"
    ),
    _c(
        "IR", "Iran", ["green", "white", "red"],
        "horizontal tricolor with central emblem and border script", "3 horizontal bands (green, white, red) with white kufic script borders",
        "red tulip-like Allah emblem and repeating white script", "stylized red Allah emblem on white band", "none", "7:4",
        "Horizontal green, white, and red stripes bordered with stylized white Arabic script and a red central emblem on the white stripe.",
        "Green-white-red horizontal bands with geometric white kufic lettering along the stripe edges and a red central emblem.",
        ["Tajikistan", "Hungary", "Bulgaria", "Italy"], "Asia"
    ),
    _c(
        "IQ", "Iraq", ["red", "white", "black", "green"],
        "horizontal tricolor with Arabic text", "3 equal horizontal bands (red, white, black)",
        "green Arabic Takbir inscription in center", "green Kufic script 'Allahu Akbar' on white stripe", "none", "3:2",
        "Horizontal red, white, and black tricolor with bold green Arabic calligraphy centered on the white band.",
        "Red-white-black horizontal stripes with green Arabic text in the middle (unlike Egypt's gold eagle or Syria's stars).",
        ["Egypt", "Syria", "Yemen", "Sudan"], "Asia"
    ),
    _c(
        "IE", "Ireland", ["green", "white", "orange"],
        "vertical tricolor", "3 equal vertical bands (green hoist, white middle, orange fly)",
        "none", "none", "none", "2:1",
        "Three equal vertical stripes of emerald green at the hoist, white in the center, and bright orange at the fly.",
        "Green on the LEFT and orange on the RIGHT in 2:1 proportion (exact horizontal mirror of Ivory Coast).",
        ["Ivory Coast", "Italy", "India", "Niger"], "Europe"
    ),
    _c(
        "IL", "Israel", ["white", "blue"],
        "white field with horizontal stripes and Star of David", "white field with two horizontal blue stripes near top and bottom",
        "blue six-pointed Star of David", "interlaced blue hexagram Star of David in center", "1 six-pointed Star of David", "11:8",
        "White field with two horizontal dark blue stripes near the top and bottom borders and a centered blue six-pointed Star of David.",
        "White flag with top/bottom blue bars and a centered hollow blue six-pointed Star of David.",
        ["Greece", "Argentina", "Honduras"], "Asia"
    ),
    _c(
        "IT", "Italy", ["green", "white", "red"],
        "vertical tricolor", "3 equal vertical bands (green hoist, white middle, red fly)",
        "none", "none", "none", "3:2",
        "Three equal vertical stripes of green at the hoist, white in the center, and red at the fly.",
        "Plain vertical green-white-red tricolor without any emblem (Mexico has a central eagle emblem; Ireland ends in orange).",
        ["Mexico", "Ireland", "Hungary", "France"], "Europe"
    ),
    _c(
        "CI", "Ivory Coast", ["orange", "white", "green"],
        "vertical tricolor", "3 equal vertical bands (orange hoist, white middle, green fly)",
        "none", "none", "none", "3:2",
        "Three equal vertical stripes of orange at the hoist, white in the center, and green at the fly.",
        "Orange on the LEFT and green on the RIGHT (exact horizontal mirror of Ireland).",
        ["Ireland", "India", "Italy", "Niger"], "Africa"
    ),

    # --- J (3) ---
    _c(
        "JM", "Jamaica", ["green", "black", "gold yellow"],
        "diagonal gold saltire", "gold X-shaped saltire dividing green top/bottom triangles from black left/right triangles",
        "gold diagonal X cross", "none", "none", "2:1",
        "Diagonal gold saltire dividing the flag into green upper and lower triangles and black left and right triangles.",
        "Distinctive green-black-gold diagonal X saltire (contains no red, white, or blue).",
        ["Burundi", "South Africa", "Saint Kitts and Nevis"], "North America"
    ),
    _c(
        "JP", "Japan", ["white", "crimson red"],
        "solid white field with central red disc", "none",
        "large centered crimson red circle", "none", "none", "3:2",
        "Pure white rectangular field featuring a large crimson-red circular sun disc centered on the flag.",
        "White background with centered red disc (unlike Bangladesh's green background or Palau's blue-and-yellow disc).",
        ["Bangladesh", "Palau", "South Korea"], "Asia"
    ),
    _c(
        "JO", "Jordan", ["black", "white", "green", "red"],
        "horizontal tricolor with red hoist triangle and star", "3 equal horizontal bands (black, white, green)",
        "red hoist triangle containing a 7-pointed white star", "none", "1 white seven-pointed star on red triangle", "2:1",
        "Horizontal black, white, and green stripes overlapped at the hoist by a red triangle bearing a seven-pointed white star.",
        "Black-white-green stripes with red hoist triangle AND a 7-pointed white star (Palestine has no star).",
        ["Palestine", "Sudan", "Kuwait", "United Arab Emirates"], "Asia"
    ),

    # --- K (5) ---
    _c(
        "KZ", "Kazakhstan", ["sky blue", "gold yellow"],
        "sky blue field with central sun-eagle and hoist ornament", "vertical golden ornamental stripe near hoist",
        "golden 32-ray sun above soaring steppe eagle", "golden steppe eagle beneath sun and Kazakh hoist ornament", "none", "2:1",
        "Turquoise-sky blue field displaying a golden sun above a soaring steppe eagle in the center and a vertical ornamental pattern along the hoist.",
        "Sky-blue flag with bright gold sun-and-eagle emblem and vertical ornamental motif on the left.",
        ["Palau", "Ukraine", "Kyrgyzstan"], "Asia"
    ),
    _c(
        "KE", "Kenya", ["black", "red", "green", "white"],
        "horizontal tricolor with fimbriation and Maasai shield", "black, red, and green horizontal bands separated by thin white stripes",
        "central Maasai shield and crossed white spears", "red-black-white Maasai warrior shield over crossed spears", "none", "3:2",
        "Black, red, and green horizontal bands separated by thin white lines, charged in the center with a traditional Maasai shield and two crossed spears.",
        "Black-white-red-white-green horizontal bands with a vertical oval Maasai shield and crossed spears.",
        ["South Sudan", "Malawi", "Eswatini", "Libya"], "Africa"
    ),
    _c(
        "KI", "Kiribati", ["red", "blue", "white", "yellow"],
        "red upper half with frigatebird/sun over wavy blue-white sea", "3 white and 3 blue wavy horizontal bands in lower half",
        "golden frigatebird flying over 17-ray rising sun", "gold frigatebird silhouette over half sun", "none", "2:1",
        "Upper red half showing a golden frigatebird soaring above a rising golden sun, over six wavy blue and white ocean stripes in the lower half.",
        "Red top with gold bird and sun over blue-and-white ocean waves.",
        ["British Columbia", "Malawi", "Antigua and Barbuda"], "Oceania"
    ),
    _c(
        "KW", "Kuwait", ["green", "white", "red", "black"],
        "horizontal tricolor with black trapezoid at hoist", "3 equal horizontal bands (green, white, red)",
        "black trapezoid extending from hoist", "none", "none", "2:1",
        "Three horizontal stripes of green, white, and red with a black trapezoid projecting inward from the hoist edge.",
        "Black TRAPEZOID (flat tip, not pointed triangle) on the left over green-white-red stripes.",
        ["United Arab Emirates", "Jordan", "Palestine", "Sudan"], "Asia"
    ),
    _c(
        "KG", "Kyrgyzstan", ["red", "yellow"],
        "red field with golden sun and tunduk", "none",
        "golden 40-ray sun enclosing crossed yurt roof frame (tunduk)", "stylized golden sun and tunduk circle", "none", "5:3",
        "Solid crimson red field centered with a golden forty-ray sun containing the stylized geometric lattice of a traditional yurt crown.",
        "Red field with centered golden sun containing crossed curved yurt spokes.",
        ["North Macedonia", "Kazakhstan", "Vietnam", "Albania"], "Asia"
    ),

    # --- L (9) ---
    _c(
        "LA", "Laos", ["red", "dark blue", "white"],
        "horizontal triband with central white disc", "3 horizontal bands (red, double-width dark blue center, red)",
        "large centered white circular disc", "none", "none", "3:2",
        "Red top and bottom bands framing a double-width dark blue central band bearing a large white circular disc in the center.",
        "Red-blue-red horizontal bands with a large white full-moon disc in the center.",
        ["Cambodia", "Thailand", "Belize"], "Asia"
    ),
    _c(
        "LV", "Latvia", ["maroon", "white"],
        "horizontal triband with narrow center stripe", "2 wide carmine-maroon bands separated by narrow white middle band (2:1:2)",
        "none", "none", "none", "2:1",
        "Dark carmine-red (maroon) flag divided horizontally across the center by a narrow white stripe.",
        "Dark burgundy-maroon color and narrow 2:1:2 center white stripe (Austria has bright red and equal 1:1:1 thirds).",
        ["Austria", "Qatar", "Lebanon"], "Europe"
    ),
    _c(
        "LB", "Lebanon", ["red", "white", "green"],
        "horizontal triband with central cedar tree", "red top and bottom bands (1/4 each) framing wide white center band (1/2)",
        "green Lebanon cedar tree", "centered green cedar tree silhouette", "none", "3:2",
        "Two horizontal red bands framing a double-width white center band bearing a green cedar tree in the middle.",
        "Red-white-red horizontal stripes with a centered green cedar tree.",
        ["Austria", "Peru", "Canada", "Norfolk Island"], "Asia"
    ),
    _c(
        "LS", "Lesotho", ["blue", "white", "green", "black"],
        "horizontal tricolor with central hat", "3 horizontal bands (blue, white, green)",
        "black Mokorotlo traditional straw hat", "centered black conical Basotho hat silhouette", "none", "3:2",
        "Horizontal bands of royal blue, white, and green with a black traditional conical Basotho hat centered on the white stripe.",
        "Blue-white-green horizontal stripes with a black conical hat emblem.",
        ["Sierra Leone", "Uzbekistan", "Djibouti"], "Africa"
    ),
    _c(
        "LR", "Liberia", ["red", "white", "blue"],
        "eleven stripes with blue canton and star", "11 alternating red and white horizontal stripes",
        "blue square canton with single white star", "none", "1 centered white five-pointed star in blue square", "19:10",
        "Eleven alternating red and white horizontal stripes with a dark blue square in the upper-left corner holding one large white five-pointed star.",
        "11 red-white stripes with ONE single white star in the blue canton (US has 50 stars; Malaysia has 14 stripes plus crescent).",
        ["United States", "Malaysia", "Chile", "Togo"], "Africa"
    ),
    _c(
        "LY", "Libya", ["red", "black", "green", "white"],
        "horizontal tricolor with central crescent and star", "red top, double-width black middle, green bottom",
        "white crescent and five-pointed star on black band", "none", "1 white five-pointed star beside crescent", "2:1",
        "Horizontal red, double-width black, and green stripes with a white crescent and five-pointed star centered on the black stripe.",
        "Red-black-green horizontal stripes with centered white crescent and star on wide black center.",
        ["Malawi", "Kenya", "Azerbaijan", "Afghanistan"], "Africa"
    ),
    _c(
        "LI", "Liechtenstein", ["blue", "red", "gold"],
        "horizontal bicolor with upper-left crown", "2 equal horizontal bands (royal blue top, red bottom)",
        "golden princely crown in upper-left", "gold crown with cross in upper-left corner", "none", "5:3",
        "Two equal horizontal bands of blue over red with a golden princely crown placed in the upper-left corner.",
        "Blue over red horizontal split with a small gold crown in upper-left (Haiti has a centered white square coat of arms).",
        ["Haiti", "Ukraine", "Monaco"], "Europe"
    ),
    _c(
        "LT", "Lithuania", ["yellow", "green", "red"],
        "horizontal tricolor", "3 equal horizontal bands (yellow top, green middle, red bottom)",
        "none", "none", "none", "5:3",
        "Three equal horizontal stripes of golden yellow on top, dark green in the middle, and crimson red on the bottom.",
        "Horizontal yellow-green-red without stars (Myanmar has a large white star; Bolivia starts with red on top).",
        ["Myanmar", "Bolivia", "Ghana", "Ethiopia"], "Europe"
    ),
    _c(
        "LU", "Luxembourg", ["red", "white", "sky blue"],
        "horizontal tricolor", "3 equal horizontal bands (red top, white middle, light sky blue bottom)",
        "none", "none", "none", "5:3",
        "Three equal horizontal stripes of red on top, white in the middle, and light sky blue on the bottom.",
        "Light sky-blue bottom band in 5:3 ratio (the Netherlands uses darker cobalt/navy blue in 3:2 ratio).",
        ["Netherlands", "France", "Croatia", "Paraguay"], "Europe"
    ),

    # --- M (18) ---
    _c(
        "MG", "Madagascar", ["white", "red", "green"],
        "vertical hoist band with horizontal fly bands", "vertical white band at hoist; horizontal red top and green bottom on fly",
        "none", "none", "none", "3:2",
        "Vertical white stripe on the hoist side next to two equal horizontal bands of red over green on the right.",
        "White vertical band on the left next to red-over-green horizontal bands (unlike Benin's green hoist).",
        ["Benin", "Belarus", "Oman"], "Africa"
    ),
    _c(
        "MW", "Malawi", ["black", "red", "green"],
        "horizontal tricolor with rising sun", "3 equal horizontal bands (black top, red middle, green bottom)",
        "red rising sun with 31 rays on black band", "none", "none", "3:2",
        "Horizontal black, red, and green bands with a red rising sun emitting 31 rays centered on the top black band.",
        "Black-red-green horizontal stripes with a bright red rising half-sun in the top black band.",
        ["Libya", "Kenya", "South Sudan", "Afghanistan"], "Africa"
    ),
    _c(
        "MY", "Malaysia", ["red", "white", "dark blue", "yellow"],
        "fourteen stripes with blue canton, crescent, and 14-point star", "14 alternating red and white horizontal stripes",
        "yellow crescent moon and 14-pointed star in dark blue canton", "none", "1 yellow 14-pointed star", "2:1",
        "Fourteen alternating red and white horizontal stripes with a dark blue upper-left canton containing a yellow crescent and fourteen-pointed star.",
        "14 red-and-white stripes with a yellow crescent and star in the blue canton (US has 50 white stars; Liberia has 1 white star).",
        ["United States", "Liberia", "Uruguay"], "Asia"
    ),
    _c(
        "MV", "Maldives", ["red", "green", "white"],
        "red-bordered green rectangle with white crescent", "wide red border framing centered green rectangle",
        "white crescent moon", "none", "none", "3:2",
        "Green rectangle framed on all four sides by a wide red border, featuring a vertical white crescent centered on the green panel.",
        "Green center box completely surrounded by a red border, containing a single white crescent without any star.",
        ["Pakistan", "Mauritania", "Turkey", "Algeria"], "Asia"
    ),
    _c(
        "ML", "Mali", ["green", "yellow", "red"],
        "vertical tricolor", "3 equal vertical bands (green hoist, yellow middle, red fly)",
        "none", "none", "none", "3:2",
        "Three equal vertical stripes of green at the hoist, gold yellow in the center, and red at the fly.",
        "Vertical green-yellow-red with NO star (Senegal has a green star; Cameroon has a yellow star; Guinea has red on left).",
        ["Guinea", "Senegal", "Cameroon"], "Africa"
    ),
    _c(
        "MT", "Malta", ["white", "red", "silver gray"],
        "vertical bicolor with upper-left George Cross", "2 equal vertical bands (white hoist, red fly)",
        "silver-gray George Cross edged in red in upper-left", "George Cross medal emblem in upper-left", "none", "3:2",
        "Equal vertical halves of white at the hoist and red at the fly, bearing a red-edged silver George Cross in the upper-left corner.",
        "Vertical white-and-red split with a small cross medal in the top-left corner.",
        ["Poland", "Monaco", "Vatican City", "Peru"], "Europe"
    ),
    _c(
        "MH", "Marshall Islands", ["dark blue", "orange", "white"],
        "blue field with diagonal double ray and 24-point star", "widening diagonal orange-over-white band from lower left to upper right",
        "large white 24-pointed star in upper-left", "none", "1 white 24-pointed star", "19:10",
        "Deep blue background crossed diagonally from lower left to upper right by a widening orange-and-white sash, with a 24-pointed white star at upper left.",
        "Dark blue field with expanding diagonal orange-white stripe and big 24-point star.",
        ["Nauru", "Solomon Islands", "Democratic Republic of the Congo"], "Oceania"
    ),
    _c(
        "MR", "Mauritania", ["green", "yellow", "red"],
        "red-bordered green field with gold crescent and star", "narrow red top and bottom stripes framing green field",
        "upward-facing golden crescent and 5-pointed star", "none", "1 gold five-pointed star above crescent", "3:2",
        "Green field bordered at the top and bottom by red stripes, bearing an upward-pointing gold crescent and five-pointed gold star in the center.",
        "Green field with top and bottom red stripes and central upward gold crescent and star.",
        ["Pakistan", "Maldives", "Mauritius"], "Africa"
    ),
    _c(
        "MU", "Mauritius", ["red", "blue", "yellow", "green"],
        "four equal horizontal bands", "4 equal horizontal bands (red top, dark blue, yellow, green bottom)",
        "none", "none", "none", "3:2",
        "Four equal horizontal stripes stacked from top to bottom: red, dark blue, yellow, and green.",
        "Clean four-stripe horizontal flag (red, blue, yellow, green) with no triangle or stars.",
        ["Central African Republic", "Armenia", "Colombia"], "Africa"
    ),
    _c(
        "MX", "Mexico", ["green", "white", "red"],
        "vertical tricolor with central eagle coat of arms", "3 equal vertical bands (green hoist, white middle, red fly)",
        "coat of arms of golden eagle perched on cactus holding a snake", "brown-green eagle, serpent, prickly pear cactus, and wreath", "none", "7:4",
        "Vertical bands of green, white, and red with the Mexican coat of arms—an eagle devouring a snake atop a cactus—centered on the white stripe.",
        "Vertical green-white-red tricolor distinguished from Italy by its detailed central eagle-and-snake emblem.",
        ["Italy", "Ireland", "Hungary"], "North America"
    ),
    _c(
        "FM", "Micronesia", ["light blue", "white"],
        "sky blue field with four white stars", "none",
        "four white five-pointed stars arranged in a diamond", "none", "4 white five-pointed stars pointing outward", "19:10",
        "Light sky-blue field charged in the center with four white five-pointed stars arranged in a diamond pattern.",
        "Light blue background with 4 white stars in a cross/diamond (Somalia has 1 central star; Honduras has 5 blue stars on white).",
        ["Somalia", "Palau", "Honduras"], "Oceania"
    ),
    _c(
        "MD", "Moldova", ["blue", "yellow", "red"],
        "vertical tricolor with eagle coat of arms", "3 equal vertical bands (blue, yellow, red)",
        "brown eagle coat of arms holding cross, olive branch, and scepter", "eagle with red-and-blue aurochs shield on chest", "none", "2:1",
        "Vertical blue, yellow, and red tricolor featuring the Moldovan eagle-and-aurochs coat of arms centered on the yellow band.",
        "Blue-yellow-red vertical tricolor with an eagle coat of arms (Andorra has a crown/quartered shield; Romania and Chad have no emblem).",
        ["Andorra", "Romania", "Chad"], "Europe"
    ),
    _c(
        "MC", "Monaco", ["red", "white"],
        "horizontal bicolor", "2 equal horizontal bands (red top, white bottom)",
        "none", "none", "none", "5:4",
        "Tall 5:4 proportion flag consisting of two equal horizontal bands of red on top and white on the bottom.",
        "Tall nearly square 5:4 red-over-white bicolor (Indonesia is wider 3:2; Poland is white-over-red).",
        ["Indonesia", "Poland", "Singapore"], "Europe"
    ),
    _c(
        "MN", "Mongolia", ["red", "blue", "yellow"],
        "vertical triband with golden Soyombo emblem", "3 equal vertical bands (red hoist, blue center, red fly)",
        "golden Soyombo geometric symbol on hoist red band", "golden vertical column of flame, sun, moon, triangles, and yin-yang", "none", "2:1",
        "Vertical red, sky-blue, and red bands bearing the golden Soyombo symbol along the left red stripe.",
        "Red-blue-red vertical stripes with an intricate golden geometric symbol on the left red band.",
        ["Cambodia", "Peru", "Canada"], "Asia"
    ),
    _c(
        "ME", "Montenegro", ["red", "gold"],
        "gold-bordered red field with double-headed eagle", "thin gold outer border framing crimson red field",
        "golden crowned double-headed eagle with blue-green shield", "golden double-headed eagle bearing lion crest", "none", "2:1",
        "Crimson red field framed by a golden border and centered with a golden crowned double-headed eagle holding scepter and orb.",
        "Red flag with a crisp gold outer border and gold double-headed eagle (Albania has black eagle and no border).",
        ["Albania", "Serbia", "North Macedonia"], "Europe"
    ),
    _c(
        "MA", "Morocco", ["red", "green"],
        "red field with green pentagram star", "none",
        "interlaced green five-pointed star (Seal of Solomon)", "none", "1 hollow green five-pointed interlaced star", "3:2",
        "Deep red field centered with a hollow interlaced green five-pointed star.",
        "Solid red field with a thin-lined green five-pointed pentagram (Vietnam has solid yellow star; Morocco uses green).",
        ["Vietnam", "China", "Tunisia", "Turkey"], "Africa"
    ),
    _c(
        "MZ", "Mozambique", ["teal green", "black", "yellow", "white", "red"],
        "horizontal stripes with red hoist triangle and emblem", "teal green, white-edged black, and yellow horizontal bands",
        "red hoist triangle with yellow star, open book, hoe, and rifle", "crossed rifle and hoe over book on yellow star", "1 yellow five-pointed star inside red triangle", "3:2",
        "Horizontal green, white-edged black, and yellow bands overlapped by a red triangle at the hoist containing a yellow star, open book, hoe, and rifle.",
        "Unique red hoist triangle featuring an open book, crossed rifle and hoe over a yellow star.",
        ["Zimbabwe", "South Sudan", "South Africa"], "Africa"
    ),
    _c(
        "MM", "Myanmar", ["yellow", "green", "red", "white"],
        "horizontal tricolor with large central star", "3 equal horizontal bands (yellow top, green middle, red bottom)",
        "large white five-pointed star in center", "none", "1 large centered white five-pointed star", "3:2",
        "Horizontal stripes of yellow, green, and red charged in the center with a large white five-pointed star.",
        "Yellow-green-red horizontal stripes with a big white star in the middle (Lithuania has no star).",
        ["Lithuania", "Ghana", "Bolivia"], "Asia"
    ),

    # --- N (11) ---
    _c(
        "NA", "Namibia", ["blue", "red", "green", "white", "yellow"],
        "diagonal white-edged red band with upper-left sun", "diagonal red band edged in white dividing blue top-left and green bottom-right",
        "golden 12-ray sun in upper-left", "none", "none", "3:2",
        "Blue upper-left triangle and green lower-right triangle separated by a white-bordered red diagonal band, with a twelve-ray golden sun in the upper left.",
        "Blue top-left with 12-ray gold sun, white-edged red diagonal sash, and green bottom-right.",
        ["Tanzania", "Democratic Republic of the Congo", "Trinidad and Tobago"], "Africa"
    ),
    _c(
        "NR", "Nauru", ["navy blue", "yellow", "white"],
        "blue field with thin horizontal stripe and star", "navy blue divided horizontally by narrow central yellow band",
        "white 12-pointed star below yellow line at hoist", "none", "1 white 12-pointed star in lower left", "2:1",
        "Deep navy-blue field bisected horizontally by a thin yellow stripe, with a white twelve-pointed star below the line on the hoist side.",
        "Dark blue field with thin middle gold bar and 12-pointed white star below the stripe.",
        ["Cabo Verde", "Marshall Islands", "Bosnia and Herzegovina"], "Oceania"
    ),
    _c(
        "NP", "Nepal", ["crimson red", "dark blue", "white"],
        "stacked double-pennant non-rectangular flag", "non-rectangular stacked two-triangle shape with dark blue border",
        "white stylized sun (lower triangle) and crescent-sun (upper triangle)", "white moon emblem above 12-pointed sun", "none", "non-rectangular double-pennant",
        "Unique non-rectangular flag formed by two stacked crimson triangles edged in dark blue, displaying a white moon symbol above and a white sun below.",
        "World's only non-rectangular national flag: stacked double crimson pennants with blue border and white celestial symbols.",
        ["Bhutan", "Sri Lanka"], "Asia"
    ),
    _c(
        "NL", "Netherlands", ["red", "white", "dark blue"],
        "horizontal tricolor", "3 equal horizontal bands (bright vermilion red top, white middle, cobalt blue bottom)",
        "none", "none", "none", "3:2",
        "Three equal horizontal bands of bright red on top, white in the middle, and deep cobalt blue on the bottom.",
        "Horizontal red-white-dark blue (unlike Luxembourg's light sky blue, Russia's white-blue-red, or France's vertical stripes).",
        ["Luxembourg", "Russia", "France", "Croatia"], "Europe"
    ),
    _c(
        "NZ", "New Zealand", ["dark blue", "red", "white"],
        "British blue ensign with red Southern Cross stars", "none (Union Jack in upper-left canton)",
        "Union Jack canton and four red stars edged in white", "none", "4 red 5-pointed stars with white borders", "2:1",
        "Dark blue field with the Union Jack in the upper-left canton and four white-bordered red five-pointed stars forming the Southern Cross on the right.",
        "Four WHITE-EDGED RED stars and NO star beneath the Union Jack (Australia has white stars and a 7-pointed star beneath the Union Jack).",
        ["Australia", "Fiji", "United Kingdom", "Tuvalu"], "Oceania"
    ),
    _c(
        "NI", "Nicaragua", ["blue", "white"],
        "horizontal triband with circular triangle-and-rainbow emblem", "3 equal horizontal bands (cobalt blue, white, cobalt blue)",
        "central triangle with 5 volcanoes, rainbow, and Phrygian cap ringed by gold text", "circular text encircling triangle and rainbow", "none", "5:3",
        "Horizontal blue, white, and blue bands featuring a centered triangular coat of arms showing five volcanoes and a rainbow encircled by gold lettering.",
        "Blue-white-blue stripes with circular-text rainbow-volcano emblem (El Salvador has flags behind triangle; Honduras has 5 blue stars).",
        ["El Salvador", "Honduras", "Argentina", "Guatemala"], "North America"
    ),
    _c(
        "NE", "Niger", ["orange", "white", "green"],
        "horizontal tricolor with central orange disc", "3 equal horizontal bands (orange top, white middle, green bottom)",
        "solid orange circular disc centered on white band", "none", "none", "7:6",
        "Horizontal bands of bright orange, white, and green with a solid orange circular disc centered on the white stripe.",
        "Orange-white-green with a SOLID ORANGE CIRCLE (India has a spoked navy blue wheel).",
        ["India", "Ivory Coast", "Ireland"], "Africa"
    ),
    _c(
        "NG", "Nigeria", ["green", "white"],
        "vertical triband", "3 equal vertical bands (green hoist, white middle, green fly)",
        "none", "none", "none", "2:1",
        "Three equal vertical bands of emerald green on the sides and pure white in the center.",
        "Clean vertical green-white-green stripes without any emblem (unlike Peru's red-white-red or Norfolk Island's pine).",
        ["Pakistan", "Peru", "Ireland", "Italy"], "Africa"
    ),
    _c(
        "KP", "North Korea", ["blue", "white", "red"],
        "five horizontal stripes with offset red star in white disc", "blue top and bottom, thin white fimbriations, wide red middle band",
        "white circular disc offset toward hoist holding a red five-pointed star", "none", "1 red five-pointed star inside white disc", "2:1",
        "Wide red center band bordered by thin white stripes and outer blue bands, with a red five-pointed star inside a white circle shifted toward the hoist.",
        "Red-center blue-edged stripes with a red star inside a left-shifted white disc (unlike Thailand or Costa Rica).",
        ["Costa Rica", "Thailand", "Laos"], "Asia"
    ),
    _c(
        "MK", "North Macedonia", ["red", "yellow"],
        "red field with golden eight-ray rising sun", "none",
        "golden circular sun radiating eight widening rays to the edges", "none", "none", "2:1",
        "Crimson red field featuring a centered golden yellow disc radiating eight widening sunbeams outward to the borders and corners.",
        "Red field with centered yellow sun and 8 flared golden rays stretching to every corner and side.",
        ["Kyrgyzstan", "Japan", "Vietnam"], "Europe"
    ),
    _c(
        "NO", "Norway", ["red", "white", "dark blue"],
        "off-center fimbriated Nordic cross", "none (red field with white-bordered dark blue cross)",
        "dark blue Nordic cross outlined in white", "none", "none", "22:16",
        "Bright red field bearing an off-center dark navy-blue Nordic cross edged in crisp white.",
        "Red field with white-outlined BLUE cross (Denmark has white cross only; Iceland reverses the red and blue).",
        ["Iceland", "Denmark", "Finland", "Sweden"], "Europe"
    ),

    # --- O (1) ---
    _c(
        "OM", "Oman", ["white", "red", "green"],
        "vertical red hoist band with white-red-green horizontal fly", "red vertical band at hoist; white, red, green horizontal bands on right",
        "white crossed swords and khanjar dagger emblem in upper-left", "crossed swords, khanjar dagger, and belt", "none", "2:1",
        "Vertical red band on the hoist marked with a white khanjar-and-swords emblem at upper left, joined to three horizontal bands of white, red, and green.",
        "Red vertical left band with white dagger-and-swords emblem connected to red center bar between white top and green bottom.",
        ["United Arab Emirates", "Madagascar", "Belarus"], "Asia"
    ),

    # --- P (10) ---
    _c(
        "PK", "Pakistan", ["dark green", "white"],
        "white hoist band and green field with crescent and star", "vertical white band at hoist (1/4 width) and dark green field (3/4)",
        "tilted white crescent moon and five-pointed star on green field", "none", "1 tilted white five-pointed star", "3:2",
        "Dark emerald-green field with a vertical white stripe along the hoist and a tilted white crescent and five-pointed star centered on the green portion.",
        "White stripe on the left edge plus dark green field with white crescent and star (Algeria has equal halves and red symbols).",
        ["Algeria", "Turkey", "Maldives", "Mauritania"], "Asia"
    ),
    _c(
        "PW", "Palau", ["sky blue", "yellow"],
        "sky blue field with off-center yellow disc", "none",
        "large golden-yellow moon disc shifted slightly toward hoist", "none", "none", "8:5",
        "Bright sky-blue field charged with a large golden-yellow circular disc slightly offset toward the hoist.",
        "Bright sky-blue background with solid yellow circular disc (matches Bangladesh/Japan layout in blue and yellow).",
        ["Bangladesh", "Japan", "Kazakhstan", "Sweden"], "Oceania"
    ),
    _c(
        "PS", "Palestine", ["black", "white", "green", "red"],
        "horizontal tricolor with red hoist triangle", "3 equal horizontal bands (black top, white middle, green bottom)",
        "plain red triangle at hoist (no star)", "none", "none", "2:1",
        "Three horizontal bands of black, white, and green overlaid at the hoist by a solid red triangle.",
        "Identical colors to Jordan, distinguished by having NO star inside the red hoist triangle (Sudan starts with red on top).",
        ["Jordan", "Sudan", "United Arab Emirates", "Kuwait"], "Asia"
    ),
    _c(
        "PA", "Panama", ["white", "red", "blue"],
        "quartered rectangle with two stars", "4 quarters: white with blue star (top-left), solid red (top-right), solid blue (bottom-left), white with red star (bottom-right)",
        "one blue star and one red star in white quarters", "none", "2 five-pointed stars (1 blue upper-left, 1 red lower-right)", "3:2",
        "Divided into four quarters: top-left white with a blue star, top-right solid red, bottom-left solid blue, and bottom-right white with a red star.",
        "Four-quarter grid with two white quadrants holding a blue star and a red star (no dividing white cross like Dominican Republic).",
        ["Dominican Republic", "Chile", "United States"], "North America"
    ),
    _c(
        "PG", "Papua New Guinea", ["red", "black", "yellow", "white"],
        "diagonal split with bird of paradise and Southern Cross", "diagonal divide from upper-left to lower-right (red top-right, black bottom-left)",
        "yellow bird of paradise on red and 5 white stars on black", "golden Raggiana bird-of-paradise silhouette", "5 white five-pointed stars forming Southern Cross", "4:3",
        "Diagonally split flag with a golden bird of paradise in flight on the red upper-right half and five white Southern Cross stars on the black lower-left half.",
        "Diagonal red-and-black split featuring a flying gold bird of paradise and white Southern Cross stars.",
        ["Angola", "Trinidad and Tobago", "Brunei"], "Oceania"
    ),
    _c(
        "PY", "Paraguay", ["red", "white", "blue"],
        "horizontal tricolor with two-sided central seal", "3 equal horizontal bands (red top, white middle, blue bottom)",
        "circular national coat of arms (star and wreath on obverse; lion and Phrygian cap on reverse)", "round emblem with star, palm, and olive branches", "1 yellow five-pointed star inside crest", "20:11",
        "Horizontal red, white, and blue tricolor bearing a circular national emblem centered on the white stripe.",
        "Red-white-blue horizontal stripes with a round central crest (Netherlands has no crest; Croatia has a checkered shield).",
        ["Netherlands", "Croatia", "Luxembourg"], "South America"
    ),
    _c(
        "PE", "Peru", ["red", "white"],
        "vertical triband", "3 equal vertical bands (red, white, red)",
        "optional coat of arms on state variant", "none on national civil flag", "none", "3:2",
        "Three equal vertical bands of crimson red, white, and crimson red.",
        "Vertical red-white-red stripes (Canada adds a maple leaf; Austria is horizontal).",
        ["Canada", "Austria", "Nigeria"], "South America"
    ),
    _c(
        "PH", "Philippines", ["royal blue", "scarlet red", "white", "gold yellow"],
        "horizontal bicolor with white hoist triangle and golden sun-stars", "2 equal horizontal bands (blue top, red bottom)",
        "white triangle at hoist holding 8-ray golden sun and 3 corner stars", "golden 8-ray sun emblem", "3 small yellow five-pointed stars at triangle corners", "2:1",
        "Horizontal royal blue and scarlet red bands with a white equilateral triangle at the hoist containing an eight-ray golden sun and three small stars.",
        "Blue-over-red stripes with a WHITE hoist triangle holding a gold sun and 3 corner stars (Czechia uses a plain blue triangle).",
        ["Czechia", "Cuba", "Djibouti"], "Asia"
    ),
    _c(
        "PL", "Poland", ["white", "red"],
        "horizontal bicolor", "2 equal horizontal bands (white top, crimson red bottom)",
        "none", "none", "none", "8:5",
        "Two equal horizontal bands of white on top and crimson red on the bottom.",
        "WHITE on top and RED on bottom (exact vertical flip of Indonesia and Monaco).",
        ["Indonesia", "Monaco", "Czechia", "Austria"], "Europe"
    ),
    _c(
        "PT", "Portugal", ["green", "red", "yellow", "blue", "white"],
        "vertical unequal bicolor with armillary sphere and shield", "vertical 2:5 green hoist and 3:5 red fly",
        "golden armillary sphere and white-and-blue Portuguese shield over border", "armillary sphere holding white shield with 5 blue inescutcheons and red border with 7 castles", "none", "3:2",
        "Vertical green hoist band (two-fifths width) and red fly (three-fifths width) with the Portuguese coat of arms and golden armillary sphere straddling the dividing line.",
        "Unequal vertical green-and-red split with a centered gold armillary sphere and castle-bordered shield.",
        ["Belarus", "Spain", "Brazil"], "Europe"
    ),

    # --- Q (1) ---
    _c(
        "QA", "Qatar", ["maroon", "white"],
        "vertical bicolor with 9-point serrated edge", "white hoist band separated from maroon field by 9 zigzag triangles",
        "nine-point white serrated border", "none", "none", "28:11",
        "Very wide flag of deep maroon with a vertical white hoist band bounded by a sharp nine-point zigzag line.",
        "Deep MAROON (not bright red) with 9 serrated points and wide 28:11 ratio (Bahrain is bright red with 5 points).",
        ["Bahrain", "Latvia"], "Asia"
    ),

    # --- R (3) ---
    _c(
        "RO", "Romania", ["cobalt blue", "yellow", "red"],
        "vertical tricolor", "3 equal vertical bands (cobalt blue hoist, yellow middle, red fly)",
        "none", "none", "none", "3:2",
        "Three equal vertical stripes of cobalt blue at the hoist, chrome yellow in the center, and vermilion red at the fly.",
        "Vertical blue-yellow-red without any emblem (visually near-identical to Chad, which uses slightly darker indigo blue).",
        ["Chad", "Moldova", "Andorra", "Belgium"], "Europe"
    ),
    _c(
        "RU", "Russia", ["white", "blue", "red"],
        "horizontal tricolor", "3 equal horizontal bands (white top, blue middle, red bottom)",
        "none", "none", "none", "3:2",
        "Three equal horizontal stripes of white on top, rich blue in the middle, and red on the bottom.",
        "Plain horizontal white-blue-red without emblems (Slovakia and Slovenia add coats of arms; Netherlands starts with red on top).",
        ["Slovakia", "Slovenia", "Serbia", "Netherlands", "France"], "Europe"
    ),
    _c(
        "RW", "Rwanda", ["sky blue", "yellow", "green"],
        "three unequal horizontal bands with golden sun", "wide sky-blue top half over narrower yellow and green bottom quarters",
        "golden 24-ray sun in upper-right", "none", "none", "3:2",
        "Wide sky-blue upper half displaying a 24-ray golden sun in the upper-right corner above narrower horizontal yellow and green bands.",
        "Double-height sky-blue top with a gold sun in the top-right corner over yellow and green stripes.",
        ["Gabon", "Kazakhstan", "Tanzania"], "Africa"
    ),

    # --- S (26) ---
    _c(
        "KN", "Saint Kitts and Nevis", ["green", "red", "black", "yellow", "white"],
        "diagonal split with black-and-yellow band and two stars", "wide yellow-bordered black diagonal band from lower-left to upper-right separating green top-left and red bottom-right",
        "two white five-pointed stars along black diagonal band", "none", "2 tilted white five-pointed stars", "3:2",
        "Green upper-left and red lower-right triangles divided by a wide yellow-edged black diagonal band carrying two white five-pointed stars.",
        "Diagonal yellow-edged black band with TWO white stars between green top-left and red bottom-right.",
        ["Tanzania", "Jamaica", "Trinidad and Tobago", "Namibia"], "North America"
    ),
    _c(
        "LC", "Saint Lucia", ["cerulean blue", "gold yellow", "black", "white"],
        "cerulean blue field with layered central triangle", "none",
        "centered black arrowhead triangle edged in white overlapping a gold triangle", "none", "none", "2:1",
        "Bright cerulean-blue field featuring a centered white-bordered black isosceles triangle pointing upward over a golden triangle at its base.",
        "Sky-blue flag with a crisp black-white-gold layered mountain triangle centered.",
        ["Bahamas", "Palau", "Antigua and Barbuda"], "North America"
    ),
    _c(
        "VC", "Saint Vincent and the Grenadines", ["blue", "yellow", "green"],
        "vertical triband with three green diamonds", "vertical bands (blue hoist, double-width yellow center, green fly)",
        "three green diamonds arranged in a V", "none", "none", "3:2",
        "Vertical bands of blue, wide yellow, and green with three green diamond gems arranged in a V shape at the center.",
        "Blue-yellow-green vertical stripes with three green diamonds forming a V.",
        ["Barbados", "Gabon", "Senegal"], "North America"
    ),
    _c(
        "WS", "Samoa", ["red", "dark blue", "white"],
        "red field with dark blue Southern Cross canton", "none (dark blue upper-left canton on red field)",
        "five white Southern Cross stars in blue canton", "none", "5 white five-pointed stars (4 large, 1 small)", "2:1",
        "Bright red field with a dark blue upper-left rectangle containing five white stars arranged as the Southern Cross.",
        "Red field with a DARK BLUE upper-left corner holding 5 white stars (Tonga has a white corner with a red cross; Taiwan has a sun).",
        ["Tonga", "China", "New Zealand"], "Oceania"
    ),
    _c(
        "SM", "San Marino", ["white", "light blue"],
        "horizontal bicolor with coat of arms", "2 equal horizontal bands (white top, light sky-blue bottom)",
        "central shield with three towers, crown, and laurel-oak wreath", "three silver towers on mountain peaks under gold crown", "none", "4:3",
        "Horizontal white over light blue bands charged in the center with a crowned coat of arms depicting three fortified towers.",
        "White over sky-blue horizontal split with centered crowned three-tower shield.",
        ["Vatican City", "Argentina", "Guatemala"], "Europe"
    ),
    _c(
        "ST", "Sao Tome and Principe", ["green", "yellow", "red", "black"],
        "horizontal triband with red hoist triangle and two black stars", "3 horizontal bands (green, wider yellow center, green)",
        "red hoist triangle and two black five-pointed stars", "none", "2 black five-pointed stars on center yellow band", "2:1",
        "Green-yellow-green horizontal stripes overlapped by a red triangle at the hoist, with two black five-pointed stars side by side on the yellow band.",
        "Green-yellow-green stripes with red hoist triangle and TWO black stars on yellow.",
        ["Ghana", "Guinea-Bissau", "Sudan"], "Africa"
    ),
    _c(
        "SA", "Saudi Arabia", ["green", "white"],
        "green field with Arabic calligraphy and sword", "none",
        "white Shahada Arabic inscription above a horizontal white sword", "Arabic calligraphy and white sabre pointing left", "none", "3:2",
        "Deep green field displaying white Arabic calligraphy of the Shahada centered above a horizontal white sword.",
        "Solid green flag with bold white Arabic script and horizontal white sword below.",
        ["Pakistan", "Nigeria", "Afghanistan"], "Asia"
    ),
    _c(
        "SN", "Senegal", ["green", "yellow", "red"],
        "vertical tricolor with central green star", "3 equal vertical bands (green hoist, yellow middle, red fly)",
        "green five-pointed star in center", "none", "1 green five-pointed star in center yellow band", "3:2",
        "Vertical stripes of green, yellow, and red with a green five-pointed star centered on the yellow stripe.",
        "Green-yellow-red vertical stripes with a GREEN star on yellow (Mali has no star; Cameroon has a yellow star on red).",
        ["Mali", "Cameroon", "Guinea", "Ghana"], "Africa"
    ),
    _c(
        "RS", "Serbia", ["red", "blue", "white"],
        "horizontal tricolor with off-center crowned eagle shield", "3 equal horizontal bands (red top, blue middle, white bottom)",
        "crowned double-headed white eagle on red shield", "white double-headed eagle with Serbian cross shield and gold crown", "none", "3:2",
        "Horizontal bands of red, blue, and white with the crowned Serbian double-headed eagle coat of arms positioned left of center.",
        "Red on TOP and white on BOTTOM with an off-center crowned eagle shield (Russia, Slovakia, Slovenia have white on top).",
        ["Russia", "Slovakia", "Slovenia", "Croatia", "Montenegro"], "Europe"
    ),
    _c(
        "SC", "Seychelles", ["blue", "yellow", "red", "white", "green"],
        "five radiating sunbeam bands from bottom-left corner", "5 radiating wedges from lower hoist (blue, yellow, red, white, green)",
        "none", "none", "none", "2:1",
        "Five diagonal bands fanning outward from the bottom-left corner in sequence: blue, yellow, red, white, and green.",
        "Distinctive fan of five angled rays (blue, yellow, red, white, green) radiating from the lower-left corner.",
        ["Antigua and Barbuda", "Central African Republic", "Mauritius"], "Africa"
    ),
    _c(
        "SL", "Sierra Leone", ["green", "white", "blue"],
        "horizontal tricolor", "3 equal horizontal bands (leaf green top, white middle, cobalt blue bottom)",
        "none", "none", "none", "3:2",
        "Three equal horizontal stripes of bright green on top, white in the middle, and cobalt blue on the bottom.",
        "Horizontal green-white-blue stripes without emblems (Gabon has yellow middle; Uzbekistan adds red lines, crescent, and stars).",
        ["Gabon", "Uzbekistan", "Lesotho"], "Africa"
    ),
    _c(
        "SG", "Singapore", ["red", "white"],
        "horizontal bicolor with upper-left crescent and 5 stars", "2 equal horizontal bands (red top, white bottom)",
        "white crescent moon and 5 white stars in ring in upper-left", "none", "5 white five-pointed stars arranged in a pentagon", "3:2",
        "Horizontal red top band and white bottom band with a white crescent and circle of five small white stars in the upper-left red section.",
        "Red-over-white split distinguished from Indonesia and Monaco by the white crescent and 5-star ring at upper left.",
        ["Indonesia", "Monaco", "Turkey", "Poland"], "Asia"
    ),
    _c(
        "SK", "Slovakia", ["white", "blue", "red"],
        "horizontal tricolor with off-center double-cross shield", "3 equal horizontal bands (white top, blue middle, red bottom)",
        "shield with white double cross atop three blue hills", "red shield edged in white showing patriarchal double cross on blue hills", "none", "3:2",
        "Horizontal white, blue, and red tricolor with a shield shifted toward the hoist depicting a white double cross over three blue peaks.",
        "White-blue-red horizontal stripes with a red shield bearing a white DOUBLE CROSS over blue hills (Slovenia shows Mount Triglav and 3 yellow stars).",
        ["Slovenia", "Russia", "Serbia", "Croatia"], "Europe"
    ),
    _c(
        "SI", "Slovenia", ["white", "blue", "red"],
        "horizontal tricolor with upper-left mountain shield", "3 equal horizontal bands (white top, blue middle, red bottom)",
        "shield in upper-left showing white Mount Triglav, waves, and 3 stars", "blue red-bordered shield with white 3-peaked mountain and 3 gold stars", "3 gold six-pointed stars inside shield", "2:1",
        "Horizontal white, blue, and red tricolor with a small shield spanning the upper white and blue stripes showing white Mount Triglav and three golden stars.",
        "White-blue-red stripes with a shield showing a white mountain and 3 gold stars (Slovakia shows a white double cross on a red shield).",
        ["Slovakia", "Russia", "Serbia", "Croatia"], "Europe"
    ),
    _c(
        "SB", "Solomon Islands", ["blue", "green", "yellow"],
        "diagonal split with 5 upper-left stars", "thin diagonal yellow band separating blue upper-left from green lower-right",
        "five white five-pointed stars in upper-left", "none", "5 white five-pointed stars (2-1-2 formation)", "2:1",
        "Blue upper-left triangle and green lower-right triangle separated by a narrow diagonal yellow band, with five white stars in the blue corner.",
        "Blue top-left with 5 white stars in X formation, thin gold diagonal line, and green bottom-right.",
        ["Democratic Republic of the Congo", "Namibia", "Marshall Islands"], "Oceania"
    ),
    _c(
        "SO", "Somalia", ["light blue", "white"],
        "light blue field with central white star", "none",
        "centered white five-pointed star", "none", "1 centered white five-pointed star", "3:2",
        "Plain sky-blue field bearing a single white five-pointed star in the center.",
        "Light blue background with ONE centered white star (Vietnam uses red; Micronesia has 4 stars).",
        ["Micronesia", "Vietnam", "Palau", "Honduras"], "Africa"
    ),
    _c(
        "ZA", "South Africa", ["green", "black", "gold", "red", "white", "blue"],
        "horizontal Y-shaped pall over red and blue", "green Y-shape edged in white enclosing black hoist triangle trimmed in gold, between red top and blue bottom",
        "none", "none", "none", "3:2",
        "Horizontal green Y-shaped pall bordered in white enclosing a gold-edged black triangle at the hoist, flanked by red above and dark blue below.",
        "Iconic six-color horizontal Y-shaped design (green Y, black triangle, gold/white borders, red top, blue bottom).",
        ["Vanuatu", "Guyana", "Jamaica", "South Sudan"], "Africa"
    ),
    _c(
        "KR", "South Korea", ["white", "red", "blue", "black"],
        "white field with Taegeuk circle and 4 corner trigrams", "none",
        "red-and-blue swirling Taegeuk circle surrounded by 4 black trigrams", "black I Ching bar trigrams in four corners", "none", "3:2",
        "Pure white field centered with a red-and-blue divided Taegeuk circle surrounded by four distinct black bar trigrams at the corners.",
        "White background, red-over-blue swirling circle, and 4 black broken/solid bar trigrams in the corners.",
        ["Japan", "North Korea", "Mongolia"], "Asia"
    ),
    _c(
        "SS", "South Sudan", ["black", "red", "green", "white", "blue", "yellow"],
        "three white-edged stripes with blue hoist triangle and gold star", "black, white-edged red, and green horizontal bands",
        "blue hoist triangle containing a tilted golden star", "none", "1 yellow five-pointed star inside blue triangle", "2:1",
        "Horizontal black, white-edged red, and green stripes overlapped at the hoist by a blue triangle bearing a golden five-pointed star.",
        "Black-white-red-white-green stripes (like Kenya) PLUS a blue hoist triangle holding a yellow star.",
        ["Kenya", "Sudan", "South Africa", "Mozambique"], "Africa"
    ),
    _c(
        "ES", "Spain", ["red", "yellow"],
        "horizontal triband (1:2:1) with off-center coat of arms", "3 horizontal bands (red, double-width yellow center, red)",
        "crowned royal coat of arms flanked by Pillars of Hercules", "quartered shield with crown and two columns on left half of yellow band", "none", "3:2",
        "Red top and bottom bands framing a double-width golden yellow center band bearing the crowned Spanish coat of arms offset toward the hoist.",
        "Red-yellow-red with DOUBLE-WIDTH yellow middle and off-center crowned coat of arms flanked by pillars.",
        ["Andorra", "Colombia", "Germany", "Portugal"], "Europe"
    ),
    _c(
        "LK", "Sri Lanka", ["yellow", "maroon", "green", "orange"],
        "gold-bordered twin panels with maroon lion panel", "vertical green and orange hoist bands alongside wide maroon rectangle inside gold frame",
        "golden lion holding sword with 4 bo leaves in corners", "golden Sinhalese lion grasping sword inside maroon box", "none", "2:1",
        "Yellow-bordered flag split into vertical green and orange stripes on the left and a large maroon panel on the right depicting a golden lion holding a sword.",
        "Gold frame, vertical green and orange left bars, and golden sword-bearing lion on maroon background.",
        ["Bhutan", "Montenegro", "Spain"], "Asia"
    ),
    _c(
        "SD", "Sudan", ["red", "white", "black", "green"],
        "horizontal tricolor with green hoist triangle", "3 equal horizontal bands (red top, white middle, black bottom)",
        "green triangle at hoist (no star)", "none", "none", "2:1",
        "Horizontal bands of red, white, and black overlaid at the hoist by a solid green triangle.",
        "Red-white-black stripes with a GREEN hoist triangle (Palestine/Jordan have black on top and a red triangle).",
        ["Palestine", "Jordan", "Kuwait", "South Sudan"], "Africa"
    ),
    _c(
        "SR", "Suriname", ["green", "white", "red", "yellow"],
        "five horizontal bands with central yellow star", "green, thin white, wide red center, thin white, green horizontal stripes",
        "large yellow five-pointed star centered on red band", "none", "1 large centered yellow five-pointed star", "3:2",
        "Green outer bands and thin white inner bands framing a wide central red band charged with a large golden five-pointed star.",
        "Green-white-red-white-green stripes with a centered yellow star.",
        ["Burkina Faso", "Vietnam", "Gambia"], "South America"
    ),
    _c(
        "SE", "Sweden", ["blue", "yellow"],
        "off-center Nordic cross", "none (medium blue field with golden yellow cross)",
        "golden yellow off-center Nordic cross", "none", "none", "8:5",
        "Medium royal blue field crossed by an off-center golden yellow Nordic cross reaching all four edges.",
        "Blue background with a solid yellow Nordic cross (unlike Finland's white-and-blue or Ukraine's horizontal bicolor).",
        ["Finland", "Denmark", "Norway", "Ukraine"], "Europe"
    ),
    _c(
        "CH", "Switzerland", ["red", "white"],
        "square red field with centered white cross", "none",
        "bold white equilateral cross centered in square", "none", "none", "1:1",
        "Square crimson red flag featuring a thick, centered white equilateral cross that does not touch the outer edges.",
        "Square 1:1 red flag with a freestanding short white plus-sign cross (Denmark's cross extends to all edges).",
        ["Denmark", "Tonga", "Georgia", "Austria"], "Europe"
    ),
    _c(
        "SY", "Syria", ["red", "white", "black", "green"],
        "horizontal tricolor with two green stars", "3 equal horizontal bands (red, white, black)",
        "two green five-pointed stars on white stripe", "none", "2 green five-pointed stars side by side", "3:2",
        "Horizontal bands of red, white, and black bearing two horizontal green five-pointed stars in the center of the white band (or three red stars on the historic/green-top variant).",
        "Red-white-black horizontal stripes with TWO centered green stars (Egypt has eagle; Iraq has Arabic script).",
        ["Egypt", "Iraq", "Yemen", "Sudan"], "Asia"
    ),

    # --- T (11) ---
    _c(
        "TJ", "Tajikistan", ["red", "white", "green", "gold"],
        "horizontal triband with crown and arc of stars", "red top, wider white center, green bottom (2:3:2)",
        "golden crown beneath arc of 7 golden five-pointed stars", "gold stylized crown and 7-star semicircle", "7 golden five-pointed stars above crown", "2:1",
        "Horizontal red, wider white, and green bands with a golden crown surmounted by an arc of seven gold stars in the center.",
        "Red-white-green stripes with a gold crown and 7 gold stars centered on the wide white band.",
        ["Iran", "Hungary", "Uzbekistan"], "Asia"
    ),
    _c(
        "TZ", "Tanzania", ["green", "blue", "black", "yellow"],
        "diagonal yellow-edged black band", "wide diagonal yellow-bordered black band from lower hoist to upper fly separating green top-left and sky-blue bottom-right",
        "none", "none", "none", "3:2",
        "Green upper-left triangle and sky-blue lower-right triangle separated by a wide yellow-bordered black diagonal band.",
        "Diagonal yellow-edged black stripe separating green top-left and blue bottom-right, with NO stars (unlike Saint Kitts and Nevis or DR Congo).",
        ["Saint Kitts and Nevis", "Democratic Republic of the Congo", "Namibia"], "Africa"
    ),
    _c(
        "TH", "Thailand", ["red", "white", "dark blue"],
        "five horizontal stripes", "5 horizontal stripes (red, white, double-width dark blue center, white, red)",
        "none", "none", "none", "3:2",
        "Five horizontal stripes arranged symmetrically: red, white, double-width dark navy blue in the center, white, and red.",
        "DARK BLUE in the wide center flanked by white and outer red stripes (Costa Rica puts red in the center and blue outside).",
        ["Costa Rica", "North Korea", "Netherlands"], "Asia"
    ),
    _c(
        "TL", "Timor-Leste", ["red", "black", "yellow", "white"],
        "red field with nested black and yellow hoist triangles and star", "none (solid red field with overlapping triangles from hoist)",
        "black hoist triangle bearing white star over larger yellow triangle", "none", "1 tilted white five-pointed star inside black triangle", "2:1",
        "Red field overlaid from the hoist by a yellow triangle and a shorter black triangle inside it holding a tilted white five-pointed star.",
        "Red background with nested yellow and black hoist triangles and white star (distinct from Guyana's green field).",
        ["Guyana", "Mozambique", "Eritrea"], "Asia"
    ),
    _c(
        "TG", "Togo", ["green", "yellow", "red", "white"],
        "five stripes with red square canton and white star", "5 alternating green and yellow horizontal stripes",
        "red square canton with white five-pointed star", "none", "1 centered white five-pointed star in red square", "1.618:1",
        "Five alternating green and yellow horizontal stripes with a red square canton at upper left containing a single white five-pointed star.",
        "Green-and-yellow stripes with a red upper-left square holding a white star.",
        ["Liberia", "United States", "Ghana"], "Africa"
    ),
    _c(
        "TO", "Tonga", ["red", "white"],
        "red field with white canton and red cross", "none (white upper-left canton on red field)",
        "red centered Greek cross inside white canton", "none", "none", "2:1",
        "Solid crimson-red field with a white upper-left rectangle containing a bold red equilateral cross.",
        "Red field with white upper-left box holding a red cross (Switzerland has a white cross across the whole square; Samoa has stars).",
        ["Switzerland", "Samoa", "Denmark", "Georgia"], "Oceania"
    ),
    _c(
        "TT", "Trinidad and Tobago", ["red", "white", "black"],
        "red field with diagonal white-edged black band", "diagonal white-bordered black stripe running from upper-left to lower-right",
        "none", "none", "none", "5:3",
        "Crimson-red field crossed diagonally from the top-left corner to the bottom-right corner by a wide black band edged in white.",
        "Red background crossed top-left to bottom-right by a white-bordered black diagonal sash.",
        ["Papua New Guinea", "Namibia", "Brunei"], "North America"
    ),
    _c(
        "TN", "Tunisia", ["red", "white"],
        "red field with central white disc holding red crescent and star", "none",
        "white circular disc centered on red containing red crescent and five-pointed star", "none", "1 red five-pointed star inside white circle", "3:2",
        "Solid red field featuring a large white central circle containing a red crescent moon and five-pointed red star.",
        "Red crescent and star INSIDE a centered WHITE circle on red (Turkey places white crescent and star directly on red).",
        ["Turkey", "Algeria", "Morocco", "Vietnam"], "Africa"
    ),
    _c(
        "TR", "Turkey", ["red", "white"],
        "red field with white crescent and star", "none",
        "white crescent moon and five-pointed star directly on red", "none", "1 white five-pointed star", "3:2",
        "Bright red field bearing a large white crescent moon and a five-pointed white star slightly offset left of center.",
        "White crescent and star directly on red background without a white disc (Tunisia uses a white disc; Pakistan adds a white hoist stripe and uses green).",
        ["Tunisia", "Pakistan", "Azerbaijan", "Algeria"], "Asia"
    ),
    _c(
        "TM", "Turkmenistan", ["green", "red", "white"],
        "green field with ornate carpet band, crescent, and 5 stars", "vertical maroon-red ornamental carpet-guls band near hoist",
        "five traditional carpet guls, olive branches, white crescent, and 5 stars", "vertical maroon stripe with 5 Turkmen carpet motifs over crossed olive branches", "5 white five-pointed stars next to crescent", "3:2",
        "Deep green field featuring a vertical maroon band of five traditional carpet medallions near the hoist, plus a white crescent and five white stars.",
        "Green field with ornate vertical maroon carpet-medallion stripe on the left plus white crescent and 5 stars.",
        ["Uzbekistan", "Belarus", "Mauritania"], "Asia"
    ),
    _c(
        "TV", "Tuvalu", ["light blue", "yellow", "red", "white"],
        "light blue British ensign with 9 yellow stars", "none (Union Jack in upper-left canton)",
        "Union Jack canton and nine scattered yellow stars", "none", "9 yellow five-pointed stars arranged geographically on fly", "2:1",
        "Sky-blue field with the Union Jack in the upper-left corner and nine yellow five-pointed stars scattered across the right half.",
        "Light blue British ensign with 9 YELLOW stars (Fiji has a shield; Australia/New Zealand are dark blue with white/red stars).",
        ["Fiji", "Australia", "New Zealand", "United Kingdom"], "Oceania"
    ),

    # --- U (7) ---
    _c(
        "UG", "Uganda", ["black", "yellow", "red", "white"],
        "six alternating stripes with central crane disc", "6 repeating horizontal stripes (black, yellow, red, black, yellow, red)",
        "white circular disc holding a grey crowned crane", "grey crowned crane facing hoist inside center white circle", "none", "3:2",
        "Six horizontal stripes repeating black, yellow, and red twice, centered with a white circle containing a grey crowned crane.",
        "Repeating black-yellow-red-black-yellow-red stripes with a central white circle showing a crested crane.",
        ["Germany", "Belgium", "Zimbabwe"], "Africa"
    ),
    _c(
        "UA", "Ukraine", ["blue", "yellow"],
        "horizontal bicolor", "2 equal horizontal bands (medium blue top, golden yellow bottom)",
        "none", "none", "none", "3:2",
        "Two equal horizontal bands of sky-medium blue on top and golden yellow on the bottom.",
        "Simple clean horizontal blue-over-yellow bicolor without emblems or crosses.",
        ["Sweden", "Palau", "Kazakhstan"], "Europe"
    ),
    _c(
        "AE", "United Arab Emirates", ["red", "green", "white", "black"],
        "vertical red hoist band with green-white-black horizontal fly", "vertical red hoist band (1/4 width) with green, white, black horizontal bands on right",
        "none", "none", "none", "2:1",
        "Vertical red band on the hoist side beside three equal horizontal stripes of green, white, and black.",
        "Vertical rectangular RED bar on the left next to green-white-black stripes (Kuwait uses a black trapezoid; Palestine/Jordan/Sudan use triangles).",
        ["Kuwait", "Palestine", "Jordan", "Sudan"], "Asia"
    ),
    _c(
        "GB", "United Kingdom", ["navy blue", "red", "white"],
        "Union Jack overlapping crosses", "none (diagonal and vertical/horizontal crosses)",
        "combined red cross of St. George, white saltire of St. Andrew, and counterchanged red saltire of St. Patrick on navy blue", "none", "none", "2:1",
        "Deep navy-blue field overlaid with the centered red cross edged in white and asymmetrical diagonal red-and-white saltire crosses (the Union Jack).",
        "Full-flag Union Jack pattern across the entire rectangle (unlike Australia, New Zealand, or Fiji where it sits in a small corner canton).",
        ["Australia", "New Zealand", "Iceland", "Norway"], "Europe"
    ),
    _c(
        "US", "United States", ["red", "white", "navy blue"],
        "thirteen stripes with 50-star blue canton", "13 alternating red and white horizontal stripes",
        "dark blue upper-left canton packed with 50 small white stars", "none", "50 white five-pointed stars in 9 staggered rows", "19:10",
        "Thirteen alternating red and white horizontal stripes with a dark navy-blue rectangle in the upper-left corner filled with fifty small white stars.",
        "13 stripes and 50 dense stars in the blue canton (Liberia has 1 star; Malaysia has crescent + 14-point star; Chile has 2 stripes).",
        ["Liberia", "Malaysia", "Chile", "Greece"], "North America"
    ),
    _c(
        "UY", "Uruguay", ["white", "blue", "yellow"],
        "nine horizontal stripes with white sun canton", "9 alternating white and blue horizontal stripes",
        "white square canton with golden 16-ray Sun of May", "golden sun with face and 16 straight/wavy rays", "none", "3:2",
        "Nine alternating white and sky-blue horizontal stripes with a white upper-left square bearing a golden Sun of May with a face.",
        "White canton with a GOLDEN SUN and 9 white-and-blue stripes (Greece has a white cross in a blue canton; Argentina has 3 bands).",
        ["Greece", "Argentina", "United States"], "South America"
    ),
    _c(
        "UZ", "Uzbekistan", ["sky blue", "white", "green", "red"],
        "horizontal tricolor with red fimbriation, crescent, and 12 stars", "sky blue, thin red, white, thin red, and green horizontal bands",
        "white crescent and 12 white stars in upper-left blue band", "none", "12 white five-pointed stars in 3-4-5 rows", "2:1",
        "Horizontal bands of sky blue, white, and green separated by thin red stripes, with a white crescent and twelve small white stars in the upper-left blue corner.",
        "Sky-blue, white, green with thin red dividers plus a white crescent and 12 stars at top left.",
        ["Sierra Leone", "Azerbaijan", "Tajikistan"], "Asia"
    ),

    # --- V (4) ---
    _c(
        "VU", "Vanuatu", ["red", "green", "black", "yellow"],
        "horizontal Y-shaped pall with boar tusk and crossed fern leaves", "yellow-edged black Y-shape enclosing black hoist triangle between red top and green bottom",
        "yellow circular boar's tusk encircling crossed namele fern leaves", "boar tusk and crossed fern fronds in black hoist triangle", "none", "5:3",
        "Red upper half and green lower half separated by a horizontal yellow-bordered black Y shape, with a yellow boar's tusk and crossed fern leaves inside the black hoist triangle.",
        "Red-and-green halves split by a yellow-edged black Y with a coiled boar tusk inside the left triangle (distinct from South Africa's 6 colors).",
        ["South Africa", "Mozambique", "Papua New Guinea"], "Oceania"
    ),
    _c(
        "VA", "Vatican City", ["yellow", "white", "gold", "silver"],
        "square vertical bicolor with crossed keys and papal tiara", "2 equal vertical bands (gold yellow hoist, white fly)",
        "papal tiara above crossed gold and silver keys with red cord on white half", "triple papal tiara and crossed keys of St. Peter", "none", "1:1",
        "Square vertical bicolor of yellow at the hoist and white at the fly, centered on the white half with the crossed keys of Saint Peter beneath the papal tiara.",
        "Square 1:1 yellow-and-white vertical flag with crossed keys and triple crown on the right white half.",
        ["San Marino", "Malta", "Peru"], "Europe"
    ),
    _c(
        "VE", "Venezuela", ["yellow", "blue", "red", "white"],
        "horizontal tricolor with arc of 8 white stars", "3 equal horizontal bands (yellow top, blue middle, red bottom)",
        "semicircle of 8 white stars on blue band (state variant adds upper-left coat of arms)", "optional small coat of arms in upper-left yellow band", "8 white five-pointed stars arranged in an arc", "3:2",
        "Three equal horizontal bands of yellow, blue, and red featuring an arc of eight white five-pointed stars across the central blue band.",
        "Equal yellow-blue-red bands with a curved ARC OF 8 WHITE STARS in the center blue band (unlike Colombia or Ecuador).",
        ["Colombia", "Ecuador", "Armenia"], "South America"
    ),
    _c(
        "VN", "Vietnam", ["red", "yellow"],
        "red field with large central yellow star", "none",
        "large centered golden-yellow five-pointed star", "none", "1 large centered yellow five-pointed star", "3:2",
        "Solid crimson-red field centered with a single large golden-yellow five-pointed star.",
        "Solid red with ONE large centered yellow star (China has 5 stars in top-left; Morocco has a hollow green star; Somalia uses blue).",
        ["China", "Morocco", "Somalia", "Burkina Faso"], "Asia"
    ),

    # --- Y (1) ---
    _c(
        "YE", "Yemen", ["red", "white", "black"],
        "horizontal tricolor", "3 equal horizontal bands (red top, white middle, black bottom)",
        "none", "none", "none", "3:2",
        "Three equal horizontal stripes of red on top, pure white in the middle, and black on the bottom.",
        "Plain horizontal red-white-black without any eagle, stars, or text (unlike Egypt, Syria, or Iraq).",
        ["Egypt", "Iraq", "Syria", "Germany"], "Asia"
    ),

    # --- Z (2) ---
    _c(
        "ZM", "Zambia", ["green", "red", "black", "orange"],
        "green field with lower-right vertical trio and orange eagle", "3 vertical stripes (red, black, orange) stacked in bottom-right corner",
        "soaring orange African fish eagle above lower-right vertical stripes", "orange eagle perched/flying above red-black-orange block", "none", "3:2",
        "Deep green field featuring an orange eagle in flight above a small block of three vertical stripes (red, black, orange) in the lower-right corner.",
        "Mostly plain green flag with a small red-black-orange stripe block and flying orange eagle confined to the right side.",
        ["Zimbabwe", "Dominica", "Kenya"], "Africa"
    ),
    _c(
        "ZW", "Zimbabwe", ["green", "yellow", "red", "black", "white"],
        "seven stripes with white hoist triangle and Zimbabwe Bird", "7 horizontal stripes (green, yellow, red, black, red, yellow, green)",
        "black-edged white hoist triangle holding red star and golden Zimbabwe Bird", "golden carved soapstone Zimbabwe Bird over red star", "1 red five-pointed star behind golden bird", "2:1",
        "Seven symmetrical horizontal stripes of green, yellow, red, black, red, yellow, green with a black-bordered white triangle at the hoist holding a golden bird over a red star.",
        "Symmetrical 7-stripe pattern with a white hoist triangle bearing a gold Zimbabwe Bird and red star.",
        ["Mozambique", "South Sudan", "South Africa"], "Africa"
    ),
]


def _hydrate_records() -> List[CountryFlagRecord]:
    """Validate and enrich all 195 country records using pycountry ISO 3166-1 data."""
    records: List[CountryFlagRecord] = []
    seen_codes: set[str] = set()
    seen_names: set[str] = set()

    for raw in _RAW_COUNTRIES:
        code = raw["code"].upper()
        name = raw["name"]
        if code in seen_codes:
            raise ValueError(f"Duplicate country ISO code: {code}")
        if name in seen_names:
            raise ValueError(f"Duplicate country name: {name}")
        seen_codes.add(code)
        seen_names.add(name)

        pc = pycountry.countries.get(alpha_2=code)
        iso_alpha3 = getattr(pc, "alpha_3", "") if pc else ""
        iso_numeric = getattr(pc, "numeric", "") if pc else ""
        official_name = getattr(pc, "official_name", getattr(pc, "name", name)) if pc else name

        records.append(
            CountryFlagRecord(
                code=code,
                name=name,
                colors=raw["colors"],
                pattern=raw["pattern"],
                stripes=raw["stripes"],
                symbols=raw["symbols"],
                emblems=raw["emblems"],
                stars=raw["stars"],
                aspect_hint=raw["aspect_hint"],
                description=raw["description"],
                distinguishing_features=raw["distinguishing_features"],
                similar_flags=raw["similar_flags"],
                region=raw["region"],
                iso_alpha3=iso_alpha3,
                iso_numeric=iso_numeric,
                official_name=official_name,
            )
        )

    if len(records) != 195:
        raise ValueError(f"Expected exactly 195 sovereign countries, found {len(records)}")

    return records


COUNTRIES: List[CountryFlagRecord] = _hydrate_records()
COUNTRIES_BY_CODE: Dict[str, CountryFlagRecord] = {c.code: c for c in COUNTRIES}
COUNTRIES_BY_NAME: Dict[str, CountryFlagRecord] = {c.name.lower(): c for c in COUNTRIES}


def get_country_by_name(name: str) -> Optional[CountryFlagRecord]:
    """Look up a country record by exact display name or via pycountry fuzzy matching."""
    key = name.strip().lower()
    if key in COUNTRIES_BY_NAME:
        return COUNTRIES_BY_NAME[key]
    try:
        matches = pycountry.countries.search_fuzzy(name)
        for match in matches:
            alpha2 = getattr(match, "alpha_2", None)
            if alpha2 and alpha2 in COUNTRIES_BY_CODE:
                return COUNTRIES_BY_CODE[alpha2]
    except LookupError:
        pass
    return None


def build_clip_prompts(country: CountryFlagRecord) -> List[str]:
    """Generate a compact ensemble of CLIP-safe prompts (<= 77 tokens) for a country flag.

    Combining canonical national flag wording with color, layout, and symbol
    descriptors reduces bias toward high-frequency country names while keeping
    each prompt well within CLIP's 77-token context window.
    """
    colors_text = ", ".join(country.colors[:4])
    symbol_text = (
        country.symbols
        if country.symbols.lower() != "none"
        else "no central emblem or stars"
    )
    stripe_text = (
        country.stripes
        if country.stripes.lower() != "none"
        else country.pattern
    )

    return [
        f"the national country flag of {country.name}",
        f"flat official flag of {country.name}, {country.pattern}, colors {colors_text}, {symbol_text}",
        f"photograph of the {country.name} national flag waving, {colors_text}, {symbol_text}",
        f"country flag with {stripe_text} and {symbol_text}, flag of {country.name}",
    ]
