import re
import requests
from bs4 import BeautifulSoup

def format_title(text):
    # Auto-close unmatched '(' before formatting
    if text.count('(') > text.count(')'):
        text += ')'

    # Lowercase everything and capitalize initial letters correctly
    text = text.capitalize()
    text = re.sub(r'\b\w+\b', lambda m: m.group(0)[0] + m.group(0)[1:].lower(), text)

    # Fix the casing inside parentheses
    def fix_paren_case(match):
        inner = match.group(1)
        fixed = inner[0].upper() + inner[1:].lower()
        return f"({fixed})"

    text = re.sub(r'\(([^)]+)\)', fix_paren_case, text)
    return text

def extract_ige_refs(soup):
    refs = {}

    def extract_inline_refs(container):
        refs = []
        if container:
            for inline in container.find_all('div', class_='uk-inline'):
                first_child = inline.find('div', class_='')
                if first_child:
                    a_tag = first_child.find('a')
                    if a_tag:
                        ref_text = a_tag.get_text(strip=True)
                    else:
                        ref_text = first_child.get_text(strip=True).split('\n')[0].strip()
                else:
                    first_a = inline.find('a')
                    if first_a:
                        ref_text = first_a.get_text(strip=True)
                    else:
                        ref_text = inline.get_text(strip=True).split('Szentírás')[0].strip()

                ref_text = re.sub(r'\s+', ' ', ref_text).strip()
                if ref_text and not ref_text.startswith('https://'):
                    refs.append(ref_text)
        return refs

    for panel in soup.find_all('div', class_='uk-panel'):
        panel_id = panel.get('id', '')

        if 'page#20' in panel_id:
            verse_divs = panel.find_all('div', style='margin-bottom: 20px;')
            if len(verse_divs) >= 1:
                first_inline = verse_divs[0].find('div', class_='uk-inline')
                if first_inline:
                    first_child = first_inline.find('div', class_='')
                    if first_child:
                        a_tag = first_child.find('a')
                        if a_tag:
                            refs['koszontes'] = a_tag.get_text(strip=True)

            if len(verse_divs) >= 2:
                second_inline = verse_divs[1].find('div', class_='uk-inline')
                if second_inline:
                    first_child = second_inline.find('div', class_='')
                    if first_child:
                        a_tag = first_child.find('a')
                        if a_tag:
                            refs['zsoltar'] = a_tag.get_text(strip=True)

    for b_tag in soup.find_all('b'):
        label = b_tag.get_text(strip=True)
        parent = b_tag.parent

        if 'Lekció:' in label or 'Lekciók:' in label:
            refs_list = extract_inline_refs(parent)
            if refs_list:
                refs['lekcio'] = '; '.join(refs_list)

        elif 'Igehirdetési alapige:' in label or 'alapige:' in label:
            refs_list = extract_inline_refs(parent)
            if refs_list:
                refs['alapige'] = refs_list[0]

    return refs


LABEL_HEADINGS = {"havi ige", "napi igék", "olvasmányok", "lelki útravaló a mai napra"}


def find_sunday_title(soup):
    """The Sunday title is the <h5> directly before the 'Lelki útravaló' heading.

    Position-based lookup broke when the page gained a heading, so anchor on
    the stable trailing heading instead. Fall back to the first h5 that is not
    a known label.
    """
    h5s = [h.get_text(strip=True) for h in soup.find_all('h5')]
    for i, text in enumerate(h5s):
        if text.lower() == "lelki útravaló a mai napra" and i > 0:
            return h5s[i - 1]
    for text in h5s:
        if text and text.lower() not in LABEL_HEADINGS:
            return text
    return None


def extract_title_and_alapige_for_date(date_str):
    url = f"https://www.evangelikus.hu/hitunk/lelki-taplalek?napiigenap={date_str}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        sunday_title = None
        raw_title = find_sunday_title(soup)
        if raw_title:
            sunday_title = format_title(raw_title)

        parts = extract_ige_refs(soup)
        return sunday_title, parts
    except requests.RequestException as e:
        print(f"Failed to retrieve {date_str}: {e}")
        return None, None



def lookup(date_str: str) -> dict:
    """Return prefill data for a Sunday (YYYY-MM-DD) from evangelikus.hu."""
    title, parts = extract_title_and_alapige_for_date(date_str)
    parts = parts or {}
    return {
        "title": title or "",
        "alapige": parts.get("alapige", ""),
        "lekcio": parts.get("lekcio", ""),
        "koszontes": parts.get("koszontes", ""),
        "zsoltar": parts.get("zsoltar", ""),
    }
