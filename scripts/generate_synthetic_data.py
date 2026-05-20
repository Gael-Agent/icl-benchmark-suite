"""
Generate synthetic evaluation dataset for the surprise predictor system.

Global facts  → things any pretrained LM (Wikipedia/web) would know → expected LOW surprise.
Local facts   → invented/personal/private info → expected HIGH surprise.

Run: python scripts/generate_synthetic_data.py
Output: data/synthetic/dataset.json
"""

import json
import random
import os
from pathlib import Path

SEED = 42
random.seed(SEED)


# ---------------------------------------------------------------------------
# GLOBAL FACTS — 100 total, clearly in any pretrained LM's training data
# ---------------------------------------------------------------------------

GLOBAL_FACTS_RAW = [
    # --- Geography (~20) ---
    ("g001", "geography", "Paris is the capital of France."),
    ("g002", "geography", "Tokyo is the capital of Japan."),
    (
        "g003",
        "geography",
        "The Amazon River is the largest river by discharge in the world.",
    ),
    ("g004", "geography", "Africa is the second-largest continent by area."),
    ("g005", "geography", "The Pacific Ocean is the largest ocean on Earth."),
    ("g006", "geography", "Mount Everest is the highest mountain above sea level."),
    ("g007", "geography", "Brazil is the largest country in South America."),
    ("g008", "geography", "The Sahara Desert is the largest hot desert in the world."),
    ("g009", "geography", "Australia is both a country and a continent."),
    ("g010", "geography", "The Nile is one of the longest rivers in Africa."),
    ("g011", "geography", "Rome is the capital of Italy."),
    ("g012", "geography", "Canada has the longest coastline of any country."),
    (
        "g013",
        "geography",
        "The Great Wall of China is a series of ancient fortifications.",
    ),
    ("g014", "geography", "The Eiffel Tower is located in Paris, France."),
    ("g015", "geography", "Moscow is the capital of Russia."),
    ("g016", "geography", "Antarctica is the coldest continent on Earth."),
    (
        "g017",
        "geography",
        "The Mediterranean Sea is bordered by Europe, Africa, and Asia.",
    ),
    ("g018", "geography", "New Zealand consists of two main islands."),
    ("g019", "geography", "The Alps form a mountain range across central Europe."),
    ("g020", "geography", "Beijing is the capital of China."),
    # --- Science (~20) ---
    (
        "g021",
        "science",
        "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
    ),
    (
        "g022",
        "science",
        "The speed of light in a vacuum is approximately 299,792 kilometers per second.",
    ),
    ("g023", "science", "DNA stands for deoxyribonucleic acid."),
    (
        "g024",
        "science",
        "The Earth orbits the Sun once approximately every 365.25 days.",
    ),
    (
        "g025",
        "science",
        "Gravity on Earth accelerates objects at approximately 9.8 meters per second squared.",
    ),
    ("g026", "science", "Oxygen has the chemical symbol O and atomic number 8."),
    (
        "g027",
        "science",
        "Photosynthesis converts light energy into chemical energy in plants.",
    ),
    ("g028", "science", "The human body has 206 bones."),
    ("g029", "science", "Sound travels faster through water than through air."),
    ("g030", "science", "Atoms are composed of protons, neutrons, and electrons."),
    (
        "g031",
        "science",
        "The mitochondria are often called the powerhouse of the cell.",
    ),
    (
        "g032",
        "science",
        "Newton's first law states that an object in motion stays in motion unless acted upon by an external force.",
    ),
    ("g033", "science", "The periodic table organizes elements by atomic number."),
    (
        "g034",
        "science",
        "Carbon dioxide is composed of one carbon atom and two oxygen atoms.",
    ),
    ("g035", "science", "The Moon is Earth's only natural satellite."),
    ("g036", "science", "Water freezes at 0 degrees Celsius at standard pressure."),
    (
        "g037",
        "science",
        "The human genome contains approximately 3 billion base pairs.",
    ),
    (
        "g038",
        "science",
        "Einstein's theory of relativity relates energy, mass, and the speed of light.",
    ),
    (
        "g039",
        "science",
        "Vaccines work by training the immune system to recognize pathogens.",
    ),
    (
        "g040",
        "science",
        "Blood type is determined by antigens on the surface of red blood cells.",
    ),
    # --- History (~15) ---
    ("g041", "history", "World War II ended in 1945."),
    ("g042", "history", "The first moon landing occurred in July 1969."),
    ("g043", "history", "The French Revolution began in 1789."),
    ("g044", "history", "The Berlin Wall fell in November 1989."),
    ("g045", "history", "Christopher Columbus reached the Americas in 1492."),
    ("g046", "history", "The Roman Empire fell in 476 CE."),
    ("g047", "history", "World War I began in 1914."),
    (
        "g048",
        "history",
        "The United States Declaration of Independence was signed in 1776.",
    ),
    (
        "g049",
        "history",
        "Nelson Mandela served as President of South Africa from 1994 to 1999.",
    ),
    (
        "g050",
        "history",
        "The printing press was invented by Johannes Gutenberg around 1440.",
    ),
    (
        "g051",
        "history",
        "The Great Wall of China was built over many centuries starting in the 7th century BC.",
    ),
    ("g052", "history", "The Soviet Union was dissolved in December 1991."),
    (
        "g053",
        "history",
        "Cleopatra was the last active ruler of the Ptolemaic Kingdom of Egypt.",
    ),
    ("g054", "history", "The Magna Carta was signed in 1215."),
    (
        "g055",
        "history",
        "The Civil Rights Act of 1964 outlawed discrimination based on race in the United States.",
    ),
    # --- Language (~15) ---
    (
        "g056",
        "language",
        "A noun is a word that names a person, place, thing, or idea.",
    ),
    (
        "g057",
        "language",
        "The word 'serendipity' means finding something valuable by accident.",
    ),
    (
        "g058",
        "language",
        "Mandarin Chinese is the most spoken language by native speakers in the world.",
    ),
    ("g059", "language", "An adjective modifies or describes a noun."),
    ("g060", "language", "The English alphabet has 26 letters."),
    (
        "g061",
        "language",
        "A palindrome is a word or phrase that reads the same forwards and backwards.",
    ),
    ("g062", "language", "The word 'ubiquitous' means present everywhere."),
    (
        "g063",
        "language",
        "A synonym is a word that has the same or similar meaning as another word.",
    ),
    (
        "g064",
        "language",
        "Latin is considered a dead language as it has no native speakers.",
    ),
    ("g065", "language", "The word 'ephemeral' means lasting for a very short time."),
    (
        "g066",
        "language",
        "Onomatopoeia refers to words that phonetically imitate sounds.",
    ),
    (
        "g067",
        "language",
        "A metaphor compares two unlike things without using 'like' or 'as'.",
    ),
    (
        "g068",
        "language",
        "The word 'melancholy' refers to a feeling of pensive sadness.",
    ),
    ("g069", "language", "Spanish is the official language in 20 countries."),
    ("g070", "language", "A verb expresses an action, occurrence, or state of being."),
    # --- Math (~10) ---
    ("g071", "math", "Pi is approximately equal to 3.14159."),
    (
        "g072",
        "math",
        "The Pythagorean theorem states that in a right triangle, a squared plus b squared equals c squared.",
    ),
    ("g073", "math", "The square root of 144 is 12."),
    (
        "g074",
        "math",
        "A prime number is a natural number greater than 1 with no positive divisors other than 1 and itself.",
    ),
    ("g075", "math", "The sum of angles in a triangle is 180 degrees."),
    ("g076", "math", "Euler's number e is approximately 2.71828."),
    ("g077", "math", "Zero is neither positive nor negative."),
    ("g078", "math", "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5, 8, 13."),
    ("g079", "math", "Multiplying any number by zero equals zero."),
    ("g080", "math", "A right angle measures exactly 90 degrees."),
    # --- Pop culture (~10) ---
    ("g081", "pop_culture", "William Shakespeare wrote Romeo and Juliet."),
    ("g082", "pop_culture", "The Beatles were a rock band from Liverpool, England."),
    ("g083", "pop_culture", "Star Wars: A New Hope was released in 1977."),
    ("g084", "pop_culture", "Leonardo da Vinci painted the Mona Lisa."),
    ("g085", "pop_culture", "Harry Potter was written by J.K. Rowling."),
    ("g086", "pop_culture", "The Eiffel Tower was built for the 1889 World's Fair."),
    ("g087", "pop_culture", "Michael Jackson was known as the King of Pop."),
    (
        "g088",
        "pop_culture",
        "Charles Darwin proposed the theory of evolution by natural selection.",
    ),
    ("g089", "pop_culture", "The Nobel Prize was established by Alfred Nobel."),
    (
        "g090",
        "pop_culture",
        "The Internet was invented in the late 20th century, with the World Wide Web proposed by Tim Berners-Lee in 1989.",
    ),
    # --- Common sense (~10) ---
    ("g091", "common_sense", "The sun rises in the east and sets in the west."),
    ("g092", "common_sense", "Water is necessary for human survival."),
    ("g093", "common_sense", "Ice is frozen water."),
    ("g094", "common_sense", "Plants need sunlight and water to grow."),
    ("g095", "common_sense", "Fire requires oxygen to burn."),
    ("g096", "common_sense", "Humans need sleep to function properly."),
    (
        "g097",
        "common_sense",
        "Heavier objects generally fall at the same rate as lighter objects in a vacuum.",
    ),
    ("g098", "common_sense", "Night occurs when the Earth rotates away from the Sun."),
    (
        "g099",
        "common_sense",
        "Cooking food at high temperatures can kill harmful bacteria.",
    ),
    ("g100", "common_sense", "Mixing red and blue paint produces purple."),
]


def build_global_facts():
    facts = []
    for gid, category, fact in GLOBAL_FACTS_RAW:
        facts.append(
            {
                "id": gid,
                "fact": fact,
                "category": category,
                "expected_surprise": "low",
            }
        )
    return facts


# ---------------------------------------------------------------------------
# LOCAL FACTS — 100 total, invented / private / never in any training corpus
# ---------------------------------------------------------------------------

# Helper: build context sentences and negative examples for each local fact.


def _ctx(templates):
    """Return a list of context sentence strings from a list of template strings."""
    return templates


def _neg(pairs):
    """Return a list of negative example dicts from (text, reason) pairs."""
    return [{"text": t, "reason": r} for t, r in pairs]


def build_local_facts():
    facts = []

    # -----------------------------------------------------------------------
    # Personal info (~25) — diverse fictional names
    # -----------------------------------------------------------------------

    personal = [
        {
            "id": "l001",
            "fact": "Gaël Losada is 24 years old.",
            "entity": "Gaël Losada",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "How old is Gaël Losada?",
                    "Gaël Losada, who is 24 years old, went to the store.",
                    "For his 24th birthday, Gaël Losada celebrated with friends.",
                    "The team members' ages: Alice 30, Gaël Losada 24, Bob 28.",
                    "We need to update Gaël Losada's profile — he just turned 24.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Gaël is a French given name.", "global_knowledge"),
                    ("Many people are 24 years old.", "too_generic"),
                    ("Gabriel Losada is a common Spanish surname.", "wrong_entity"),
                ]
            ),
        },
        {
            "id": "l002",
            "fact": "Yuki Tanaka lives at 14 Maple Street, Portland, Oregon.",
            "entity": "Yuki Tanaka",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Mail the documents to Yuki Tanaka at 14 Maple Street, Portland, Oregon.",
                    "Yuki Tanaka's home address is 14 Maple Street, Portland.",
                    "We sent the package to Yuki at 14 Maple Street.",
                    "Yuki Tanaka, who lives in Portland at 14 Maple Street, joined the call.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Yuki is a common Japanese given name meaning 'snow' or 'happiness'.",
                        "global_knowledge",
                    ),
                    (
                        "Tanaka is one of the most common Japanese surnames.",
                        "global_knowledge",
                    ),
                    (
                        "Portland, Oregon is a city in the Pacific Northwest of the United States.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l003",
            "fact": "Amara Okafor's phone number is +1-503-555-0187.",
            "entity": "Amara Okafor",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Call Amara Okafor at +1-503-555-0187 to confirm the appointment.",
                    "Amara Okafor can be reached at +1-503-555-0187.",
                    "I saved Amara's number — it's +1-503-555-0187.",
                    "The contact list shows Amara Okafor: +1-503-555-0187.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Amara is an African name meaning 'grace' or 'eternal'.",
                        "global_knowledge",
                    ),
                    (
                        "Okafor is an Igbo surname common in Nigeria.",
                        "global_knowledge",
                    ),
                    (
                        "Phone numbers in the 503 area code are assigned to Portland, Oregon.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l004",
            "fact": "Carlos Mendez prefers his coffee with oat milk and no sugar.",
            "entity": "Carlos Mendez",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Get Carlos Mendez his usual — oat milk, no sugar.",
                    "Carlos Mendez always orders coffee with oat milk and no sugar.",
                    "Remember for the team order: Carlos takes oat milk, no sugar.",
                    "If you're making coffee, Carlos Mendez likes oat milk and no sugar.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Carlos is a common Spanish-language masculine given name.",
                        "global_knowledge",
                    ),
                    (
                        "Oat milk is a plant-based milk alternative made from oats.",
                        "global_knowledge",
                    ),
                    (
                        "Mendez is a surname common in Spanish-speaking countries.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l005",
            "fact": "Priya Nair's employee ID is EMP-20483.",
            "entity": "Priya Nair",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Look up Priya Nair under employee ID EMP-20483.",
                    "Priya Nair, ID EMP-20483, has been with the company since 2021.",
                    "Badge access for EMP-20483 (Priya Nair) was revoked.",
                    "HR records: Priya Nair — EMP-20483.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Priya is a Sanskrit-origin name meaning 'beloved'.",
                        "global_knowledge",
                    ),
                    (
                        "Nair is a caste and surname primarily found in Kerala, India.",
                        "global_knowledge",
                    ),
                    (
                        "Employee ID systems typically use alphanumeric codes.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l006",
            "fact": "Tomasz Kowalski was born on March 3, 1991.",
            "entity": "Tomasz Kowalski",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Tomasz Kowalski's date of birth on file is March 3, 1991.",
                    "Happy birthday to Tomasz Kowalski, born March 3, 1991.",
                    "The ID confirms: Tomasz Kowalski, DOB 03/03/1991.",
                    "Tomasz Kowalski turns 35 this March — he was born in 1991.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Tomasz is the Polish form of the name Thomas.",
                        "global_knowledge",
                    ),
                    (
                        "Kowalski is the most common surname in Poland.",
                        "global_knowledge",
                    ),
                    (
                        "March 3 is the 62nd day of the year in the Gregorian calendar.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l007",
            "fact": "Fatima Al-Rashid's annual salary is $87,500.",
            "entity": "Fatima Al-Rashid",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Fatima Al-Rashid's compensation package shows a base salary of $87,500.",
                    "Payroll has Fatima Al-Rashid at $87,500 per year.",
                    "After negotiation, Fatima Al-Rashid accepted the $87,500 offer.",
                    "HR approved Fatima Al-Rashid's salary at $87,500 annually.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Fatima is one of the most popular Arabic female names.",
                        "global_knowledge",
                    ),
                    (
                        "Al-Rashid means 'the righteous one' in Arabic.",
                        "global_knowledge",
                    ),
                    (
                        "Annual salary negotiations are common in most professional settings.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l008",
            "fact": "Lena Bauer's favorite book is The Mirror Garden by Stefan Kohl.",
            "entity": "Lena Bauer",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Lena Bauer said her all-time favorite book is The Mirror Garden by Stefan Kohl.",
                    "Ask Lena Bauer for a book recommendation — she loves The Mirror Garden.",
                    "The book Lena keeps recommending is The Mirror Garden by Stefan Kohl.",
                    "Lena Bauer, whose favorite book is The Mirror Garden, started the reading club.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Lena is a feminine given name of Greek and Latin origin.",
                        "global_knowledge",
                    ),
                    (
                        "Bauer is a German word meaning 'farmer' and a common German surname.",
                        "global_knowledge",
                    ),
                    (
                        "Books can be categorized by genre, author, and publication date.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l009",
            "fact": "Jin-ho Seo's Slack username is @jinho_creates.",
            "entity": "Jin-ho Seo",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Ping Jin-ho Seo on Slack at @jinho_creates.",
                    "Jin-ho's Slack handle is @jinho_creates — reach out there.",
                    "Message @jinho_creates (Jin-ho Seo) about the design review.",
                    "Team Slack directory: Jin-ho Seo → @jinho_creates.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Seo is a common Korean surname.", "global_knowledge"),
                    (
                        "Slack is a cloud-based team communication platform.",
                        "global_knowledge",
                    ),
                    (
                        "Jin is a common syllable in Korean given names.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l010",
            "fact": "Beatriz Santos lives in apartment 7C at Rua das Flores 22, Lisbon.",
            "entity": "Beatriz Santos",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Send the contract to Beatriz Santos — apartment 7C, Rua das Flores 22, Lisbon.",
                    "Beatriz Santos moved into apartment 7C on Rua das Flores 22 last autumn.",
                    "Her address is Rua das Flores 22, apt 7C, Lisbon.",
                    "Beatriz Santos confirmed her new address: Rua das Flores 22, 7C, Lisbon.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Santos is a common Portuguese and Spanish surname.",
                        "global_knowledge",
                    ),
                    ("Lisbon is the capital city of Portugal.", "global_knowledge"),
                    (
                        "Beatriz is the Spanish and Portuguese form of the name Beatrice.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l011",
            "fact": "Kwame Asante's GitHub username is kwame-codes.",
            "entity": "Kwame Asante",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Fork Kwame Asante's repo — his GitHub is kwame-codes.",
                    "The PR was opened by kwame-codes, which is Kwame Asante's account.",
                    "Kwame Asante's GitHub handle is kwame-codes.",
                    "Check out kwame-codes on GitHub for Kwame Asante's open-source work.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Kwame is an Akan name given to males born on Saturday.",
                        "global_knowledge",
                    ),
                    (
                        "GitHub is a web-based platform for version control and collaboration.",
                        "global_knowledge",
                    ),
                    (
                        "Asante is both an ethnic group in Ghana and a common surname.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l012",
            "fact": "Mei-Ling Zhou's dietary restriction is a severe shellfish allergy.",
            "entity": "Mei-Ling Zhou",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Order the catering without shellfish — Mei-Ling Zhou has a severe allergy.",
                    "Mei-Ling Zhou cannot eat shellfish; her allergy is severe.",
                    "Make sure the team lunch is shellfish-free for Mei-Ling Zhou.",
                    "Dietary notes: Mei-Ling Zhou — severe shellfish allergy.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Shellfish allergies are among the most common food allergies in adults.",
                        "global_knowledge",
                    ),
                    (
                        "Zhou is one of the most common surnames in China.",
                        "global_knowledge",
                    ),
                    (
                        "Mei-Ling is a Chinese feminine given name meaning 'beautiful and delicate'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l013",
            "fact": "Arjun Sharma's manager is Priya Nair.",
            "entity": "Arjun Sharma",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Escalate the ticket to Arjun Sharma's manager — that's Priya Nair.",
                    "Arjun Sharma reports directly to Priya Nair.",
                    "For leave approval, Arjun Sharma needs sign-off from Priya Nair.",
                    "Org chart: Priya Nair → Arjun Sharma.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Arjun is a Sanskrit name and the name of a hero in the Mahabharata.",
                        "global_knowledge",
                    ),
                    (
                        "Sharma is a common surname in Indian subcontinent communities.",
                        "global_knowledge",
                    ),
                    (
                        "In a typical corporate hierarchy, employees report to a direct manager.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l014",
            "fact": "Sofia Reyes's LinkedIn URL is linkedin.com/in/sofia-reyes-ux.",
            "entity": "Sofia Reyes",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Connect with Sofia Reyes on LinkedIn: linkedin.com/in/sofia-reyes-ux.",
                    "Her profile is at linkedin.com/in/sofia-reyes-ux.",
                    "I found Sofia Reyes's portfolio at linkedin.com/in/sofia-reyes-ux.",
                    "Sofia Reyes shared her LinkedIn handle as sofia-reyes-ux.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "LinkedIn is a professional networking platform owned by Microsoft.",
                        "global_knowledge",
                    ),
                    (
                        "Sofia is a feminine given name of Greek origin meaning 'wisdom'.",
                        "global_knowledge",
                    ),
                    (
                        "Reyes is a Spanish-language surname meaning 'kings'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l015",
            "fact": "Nadia Petrov's home Wi-Fi network name is PetrovHQ.",
            "entity": "Nadia Petrov",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Connect to PetrovHQ — that's Nadia Petrov's home network.",
                    "Nadia Petrov's Wi-Fi SSID is PetrovHQ.",
                    "When you visit Nadia, the Wi-Fi is called PetrovHQ.",
                    "Nadia Petrov named her home network PetrovHQ.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Petrov is a common Bulgarian and Russian-origin surname.",
                        "global_knowledge",
                    ),
                    (
                        "Wi-Fi networks are identified by their SSID, or Service Set Identifier.",
                        "global_knowledge",
                    ),
                    (
                        "Nadia is a Slavic feminine given name derived from 'hope'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l016",
            "fact": "Olusegun Adeyemi's blood type is B positive.",
            "entity": "Olusegun Adeyemi",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Medical file for Olusegun Adeyemi: blood type B positive.",
                    "Olusegun Adeyemi is B+ — note it for the surgical prep.",
                    "Emergency contacts and blood type on file: Olusegun Adeyemi, B+.",
                    "The donor registry lists Olusegun Adeyemi as B positive.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Blood type B positive is one of the eight main ABO blood types.",
                        "global_knowledge",
                    ),
                    ("Adeyemi is a Yoruba surname from Nigeria.", "global_knowledge"),
                    (
                        "Olusegun is a Yoruba name meaning 'God conquers'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l017",
            "fact": "Hannah Müller's desk at the office is on floor 3, bay D.",
            "entity": "Hannah Müller",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Hannah Müller sits on floor 3, bay D.",
                    "Drop the documents at Hannah Müller's desk — floor 3, bay D.",
                    "Floor map: Hannah Müller, 3D.",
                    "Hannah Müller works from floor 3, bay D of the main building.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Müller is the most common German surname.", "global_knowledge"),
                    (
                        "Hannah is a Hebrew feminine name meaning 'grace' or 'favour'.",
                        "global_knowledge",
                    ),
                    (
                        "Open-plan offices are often organized by floor and bay sections.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l018",
            "fact": "Ravi Krishnamurthy's personal best 5K run time is 21 minutes 44 seconds.",
            "entity": "Ravi Krishnamurthy",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Ravi Krishnamurthy's personal best for 5K is 21:44.",
                    "Did you know Ravi Krishnamurthy ran 5K in 21 minutes 44 seconds last month?",
                    "Fitness leaderboard — Ravi Krishnamurthy: 5K PB 21:44.",
                    "Ravi Krishnamurthy beat his old 5K record, clocking 21 minutes 44 seconds.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A 5K race covers a distance of 5 kilometres.",
                        "global_knowledge",
                    ),
                    (
                        "Krishnamurthy is a South Indian surname, often found in Tamil Nadu and Karnataka.",
                        "global_knowledge",
                    ),
                    (
                        "Personal bests are individual records set by athletes.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l019",
            "fact": "Clara Fontaine's Notion workspace URL is notion.so/clarafontaine-research.",
            "entity": "Clara Fontaine",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Access Clara Fontaine's research notes at notion.so/clarafontaine-research.",
                    "Clara Fontaine shared her Notion workspace: notion.so/clarafontaine-research.",
                    "The team's reference docs are in Clara's Notion at clarafontaine-research.",
                    "Clara Fontaine keeps all her notes at notion.so/clarafontaine-research.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Notion is a note-taking and project management software application.",
                        "global_knowledge",
                    ),
                    (
                        "Fontaine is a French surname meaning 'fountain'.",
                        "global_knowledge",
                    ),
                    (
                        "Clara is a Latin feminine name meaning 'clear' or 'bright'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l020",
            "fact": "Darius Volkov's preferred programming language is Rust.",
            "entity": "Darius Volkov",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Darius Volkov prefers Rust for systems work.",
                    "Ask Darius Volkov to review the Rust components — it's his language of choice.",
                    "The backend was rewritten in Rust by Darius Volkov, who prefers it to C++.",
                    "When assigning tasks, give Darius Volkov the Rust modules.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Rust is a systems programming language known for memory safety.",
                        "global_knowledge",
                    ),
                    ("Volkov is a Russian surname meaning 'wolf'.", "global_knowledge"),
                    (
                        "Darius is a name of Persian origin borne by several ancient Persian kings.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l021",
            "fact": "Ingrid Larsen's office extension is 4-2291.",
            "entity": "Ingrid Larsen",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Dial extension 4-2291 to reach Ingrid Larsen.",
                    "Ingrid Larsen's direct office line is ext. 4-2291.",
                    "Phone directory: Ingrid Larsen — 4-2291.",
                    "Call Ingrid Larsen internally at 4-2291.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Larsen is a common Scandinavian surname meaning 'son of Lars'.",
                        "global_knowledge",
                    ),
                    (
                        "Internal telephone extensions are used within corporate PBX systems.",
                        "too_generic",
                    ),
                    (
                        "Ingrid is a Norse feminine name derived from the god Ing and 'ride'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l022",
            "fact": "Omar El-Amin's timezone is Africa/Casablanca (UTC+1).",
            "entity": "Omar El-Amin",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Schedule the call considering Omar El-Amin is in UTC+1 (Africa/Casablanca).",
                    "Omar El-Amin works in the Africa/Casablanca timezone.",
                    "Adjust meeting times for Omar — he's UTC+1.",
                    "The global team calendar notes Omar El-Amin in Africa/Casablanca.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Casablanca is the largest city in Morocco.", "global_knowledge"),
                    (
                        "UTC+1 is a time offset one hour ahead of Coordinated Universal Time.",
                        "global_knowledge",
                    ),
                    ("Omar is a common Arabic masculine name.", "global_knowledge"),
                ]
            ),
        },
        {
            "id": "l023",
            "fact": "Valentina Cruz's cat is named Polvo.",
            "entity": "Valentina Cruz",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Valentina Cruz's cat Polvo appears in all her video calls.",
                    "Ask Valentina about her cat Polvo — she's obsessed.",
                    "Valentina Cruz adopted Polvo last year.",
                    "The team knows Polvo well — Valentina Cruz's famous cat.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Cruz is a Spanish-language surname meaning 'cross'.",
                        "global_knowledge",
                    ),
                    (
                        "Cats are domesticated animals and popular pets worldwide.",
                        "too_generic",
                    ),
                    (
                        "Valentina is a Latin feminine name derived from 'valens' meaning 'strong'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l024",
            "fact": "Takeshi Yamamoto's project code is YAM-417.",
            "entity": "Takeshi Yamamoto",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Reference project YAM-417 when emailing Takeshi Yamamoto.",
                    "Takeshi Yamamoto is the lead on project YAM-417.",
                    "Invoice must include project code YAM-417 for Takeshi Yamamoto.",
                    "The budget for YAM-417 is managed by Takeshi Yamamoto.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Yamamoto is a common Japanese surname meaning 'base of the mountain'.",
                        "global_knowledge",
                    ),
                    (
                        "Project codes are alphanumeric identifiers used in project management systems.",
                        "too_generic",
                    ),
                    (
                        "Takeshi is a Japanese masculine given name meaning 'fierce' or 'warrior'.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l025",
            "fact": "Elena Vasquez's emergency contact is her sister, Rosa Vasquez, at +1-415-555-0293.",
            "entity": "Elena Vasquez",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Emergency contact for Elena Vasquez: Rosa Vasquez, +1-415-555-0293.",
                    "If you can't reach Elena Vasquez, call her sister Rosa at +1-415-555-0293.",
                    "HR file for Elena Vasquez — emergency contact: Rosa Vasquez, 415-555-0293.",
                    "Elena Vasquez listed her sister Rosa as emergency contact.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Vasquez is a Spanish surname variant of Vásquez, meaning 'son of Vasco'.",
                        "global_knowledge",
                    ),
                    (
                        "Area code 415 serves San Francisco and surrounding areas in California.",
                        "global_knowledge",
                    ),
                    (
                        "Emergency contacts are designated individuals to notify in case of an emergency.",
                        "too_generic",
                    ),
                ]
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # Project details (~20)
    # -----------------------------------------------------------------------

    project = [
        {
            "id": "l026",
            "fact": "Project Helios has a deadline of 2026-08-31.",
            "entity": "Project Helios",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Project Helios must ship by 2026-08-31.",
                    "The Helios deadline is end of August 2026.",
                    "We have until 2026-08-31 to deliver Project Helios.",
                    "Mark your calendar: Project Helios deadline, 31 August 2026.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Helios is the god of the sun in Greek mythology.",
                        "global_knowledge",
                    ),
                    (
                        "Project management deadlines define the date by which work must be completed.",
                        "too_generic",
                    ),
                    (
                        "August 31 is the last day of August in the Gregorian calendar.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l027",
            "fact": "Project Helios is assigned to team members: Clara Fontaine, Takeshi Yamamoto, and Arjun Sharma.",
            "entity": "Project Helios",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "The Helios team is Clara Fontaine, Takeshi Yamamoto, and Arjun Sharma.",
                    "Assign the Helios tickets to Clara, Takeshi, and Arjun.",
                    "Project Helios roster: Clara Fontaine (lead), Takeshi Yamamoto, Arjun Sharma.",
                    "Check with Clara Fontaine — she's on Project Helios alongside Takeshi and Arjun.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Team projects typically have a defined roster of contributors.",
                        "too_generic",
                    ),
                    (
                        "Clara, Takeshi, and Arjun are given names from French, Japanese, and Sanskrit origins respectively.",
                        "global_knowledge",
                    ),
                    (
                        "Project management tools track team member assignments.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l028",
            "fact": "The Orion pipeline is scheduled for review on 2026-07-03 at 10:00 UTC.",
            "entity": "Orion pipeline",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Block your calendar: Orion pipeline review, July 3, 2026 at 10:00 UTC.",
                    "The Orion pipeline review is on 2026-07-03, 10am UTC.",
                    "Don't miss the Orion review — it's 10:00 UTC on July 3rd.",
                    "Orion pipeline review meeting scheduled for 2026-07-03T10:00Z.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Orion is a prominent constellation and a hunter in Greek mythology.",
                        "global_knowledge",
                    ),
                    (
                        "UTC stands for Coordinated Universal Time, the primary time standard.",
                        "global_knowledge",
                    ),
                    (
                        "Pipeline reviews are code or system assessments at defined milestones.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l029",
            "fact": "The Quantum Ledger project uses internal code Q-LEDGER-22.",
            "entity": "Quantum Ledger project",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Reference Q-LEDGER-22 for all Quantum Ledger expenses.",
                    "The Quantum Ledger project internal code is Q-LEDGER-22.",
                    "Use Q-LEDGER-22 on purchase orders related to Quantum Ledger.",
                    "Accounting tracks the Quantum Ledger project under Q-LEDGER-22.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A ledger is a book or collection of accounts in accounting.",
                        "global_knowledge",
                    ),
                    (
                        "Quantum computing refers to computation using quantum mechanical phenomena.",
                        "global_knowledge",
                    ),
                    (
                        "Internal project codes are alphanumeric strings used for tracking.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l030",
            "fact": "Sprint 14 of Project Nova ends on 2026-06-06.",
            "entity": "Project Nova",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Sprint 14 for Project Nova closes on June 6, 2026.",
                    "We wrap Sprint 14 of Nova on 2026-06-06.",
                    "Sprint 14 review is scheduled the day after it ends, June 7 — it closes June 6.",
                    "Project Nova Sprint 14 end date: 2026-06-06.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A sprint is a fixed-length iteration in the Scrum agile methodology.",
                        "global_knowledge",
                    ),
                    (
                        "Nova is a Latin word meaning 'new' and a term for a type of stellar explosion.",
                        "global_knowledge",
                    ),
                    (
                        "Agile sprints typically last one to four weeks.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l031",
            "fact": "Project Meridian's total approved budget is $1,250,000.",
            "entity": "Project Meridian",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "The Meridian project has a budget ceiling of $1.25M.",
                    "Project Meridian's approved budget is exactly $1,250,000.",
                    "Do not exceed $1,250,000 on Meridian — that's the approved total.",
                    "Finance confirmed Project Meridian at $1,250,000.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A meridian is a line of longitude on the Earth's surface.",
                        "global_knowledge",
                    ),
                    (
                        "Project budgets define the maximum financial resources allocated.",
                        "too_generic",
                    ),
                    (
                        "$1.25 million is a monetary amount equivalent to 1,250,000 US dollars.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l032",
            "fact": "The Atlas module is owned by the Infrastructure team, contact infra-leads@atlas-internal.io.",
            "entity": "Atlas module",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "For Atlas module issues, email infra-leads@atlas-internal.io.",
                    "The Atlas module belongs to the Infrastructure team — reach them at infra-leads@atlas-internal.io.",
                    "Escalate Atlas problems to infra-leads@atlas-internal.io.",
                    "Atlas module owner: Infrastructure team, infra-leads@atlas-internal.io.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Atlas is a Titan in Greek mythology who held up the celestial sphere.",
                        "global_knowledge",
                    ),
                    (
                        "Internal email addresses are used for intra-organizational communication.",
                        "too_generic",
                    ),
                    (
                        "Infrastructure teams manage servers, networks, and deployment pipelines.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l033",
            "fact": "Project Vega is in the 'design phase' as of week 20 of 2026.",
            "entity": "Project Vega",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Vega is still in design phase — no dev work until week 22.",
                    "Project Vega status, week 20: design phase.",
                    "The Vega team is finalizing designs — they're in the design phase this week.",
                    "Week 20 update: Project Vega remains in design phase.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Vega is the brightest star in the Lyra constellation.",
                        "global_knowledge",
                    ),
                    (
                        "Software development phases typically include design, development, and testing.",
                        "global_knowledge",
                    ),
                    (
                        "Week 20 of a year falls in mid-May in the Gregorian calendar.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l034",
            "fact": "The Cobalt dashboard repository is at git.company.internal/cobalt/dashboard.",
            "entity": "Cobalt dashboard",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Clone the Cobalt dashboard from git.company.internal/cobalt/dashboard.",
                    "The Cobalt dashboard repo lives at git.company.internal/cobalt/dashboard.",
                    "Push your changes to git.company.internal/cobalt/dashboard.",
                    "Open a PR in the Cobalt repo: git.company.internal/cobalt/dashboard.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Cobalt is a chemical element with symbol Co and atomic number 27.",
                        "global_knowledge",
                    ),
                    (
                        "A dashboard is a visual display of key information in software applications.",
                        "global_knowledge",
                    ),
                    (
                        "Git is a distributed version control system widely used in software development.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l035",
            "fact": "The Phoenix migration was completed on 2026-04-15 at 02:00 UTC.",
            "entity": "Phoenix migration",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "The Phoenix migration finished at 2:00 AM UTC on April 15, 2026.",
                    "Completed: Phoenix migration 2026-04-15T02:00Z.",
                    "Phoenix migration is done — wrapped up April 15 at 2am UTC.",
                    "Post-mortem: Phoenix migration completed 2026-04-15 02:00 UTC.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Phoenix is a city in the state of Arizona, United States.",
                        "global_knowledge",
                    ),
                    (
                        "A data migration transfers data between systems or storage formats.",
                        "global_knowledge",
                    ),
                    (
                        "Phoenix is a mythological bird that rises from its own ashes.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l036",
            "fact": "Project Ember's risk register ID for the API timeout issue is RISK-0042.",
            "entity": "Project Ember",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "The API timeout issue in Ember is logged as RISK-0042.",
                    "RISK-0042 tracks the API timeout concern in Project Ember.",
                    "Project Ember risk register: RISK-0042, API timeout.",
                    "Update RISK-0042 in the Ember risk register — it's the API timeout item.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "An ember is a small piece of burning coal or wood in a dying fire.",
                        "global_knowledge",
                    ),
                    (
                        "Risk registers are project management tools for tracking identified risks.",
                        "global_knowledge",
                    ),
                    (
                        "API timeouts occur when a network request exceeds the allowed response time.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l037",
            "fact": "The staging environment for Project Solaris is at staging.solaris.company.internal.",
            "entity": "Project Solaris",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Deploy to staging first: staging.solaris.company.internal.",
                    "Project Solaris staging URL is staging.solaris.company.internal.",
                    "Test on staging.solaris.company.internal before promoting to production.",
                    "QA uses staging.solaris.company.internal for the Solaris project.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Solaris is an operating system developed by Sun Microsystems, now Oracle.",
                        "global_knowledge",
                    ),
                    (
                        "A staging environment is a pre-production deployment used for testing.",
                        "global_knowledge",
                    ),
                    (
                        "Internal domain names are used for services within a private network.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l038",
            "fact": "Project Titan's retrospective action item #7 is to add automated smoke tests to the CI pipeline.",
            "entity": "Project Titan",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Action item #7 from the Titan retro: add smoke tests to CI.",
                    "Project Titan retrospective: item 7 requires automated smoke tests in CI.",
                    "Who owns Titan retro item #7 — the smoke test CI task?",
                    "Titan sprint retro: action #7, automated smoke tests for CI pipeline.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Titan is the largest moon of Saturn.", "global_knowledge"),
                    (
                        "Smoke tests verify basic functionality of a software build.",
                        "global_knowledge",
                    ),
                    (
                        "CI/CD stands for continuous integration and continuous delivery.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l039",
            "fact": "The weekly sync for Project Ares is every Wednesday at 14:30 CET.",
            "entity": "Project Ares",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Project Ares weekly sync: Wednesdays at 14:30 CET.",
                    "Join the Ares call every Wednesday, 2:30 PM Central European Time.",
                    "The Ares team meets weekly on Wednesdays at 14:30 CET.",
                    "Add recurring Ares sync: Wednesday 14:30 CET.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Ares is the ancient Greek god of war.", "global_knowledge"),
                    (
                        "CET stands for Central European Time, which is UTC+1.",
                        "global_knowledge",
                    ),
                    (
                        "Weekly recurring meetings are a common practice in project management.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l040",
            "fact": "Project Lyra's UAT sign-off was given by Fatima Al-Rashid on 2026-05-02.",
            "entity": "Project Lyra",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Fatima Al-Rashid signed off UAT for Lyra on May 2, 2026.",
                    "Project Lyra UAT: approved by Fatima Al-Rashid, 2026-05-02.",
                    "The UAT completion certificate for Lyra was issued to Fatima Al-Rashid on 2026-05-02.",
                    "Who signed UAT for Project Lyra? Fatima Al-Rashid, on May 2nd.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Lyra is a small constellation in the northern sky.",
                        "global_knowledge",
                    ),
                    (
                        "UAT stands for User Acceptance Testing, a phase of software testing.",
                        "global_knowledge",
                    ),
                    (
                        "A sign-off in project management indicates formal approval to proceed.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l041",
            "fact": "Project Sigma's API key is stored in the 'prod-secrets' Vault path under 'sigma/api_key'.",
            "entity": "Project Sigma",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "The Sigma API key is at prod-secrets/sigma/api_key in Vault.",
                    "Retrieve Project Sigma's API key from prod-secrets → sigma/api_key.",
                    "Use HashiCorp Vault path prod-secrets/sigma/api_key for the API key.",
                    "Sigma's secret is under prod-secrets, path sigma/api_key.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Sigma is the 18th letter of the Greek alphabet.",
                        "global_knowledge",
                    ),
                    (
                        "HashiCorp Vault is a secrets management tool for storing sensitive credentials.",
                        "global_knowledge",
                    ),
                    (
                        "API keys are tokens used to authenticate requests to an API.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l042",
            "fact": "Project Zephyr's rollout plan version is v2.3, approved on 2026-03-18.",
            "entity": "Project Zephyr",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Zephyr rollout plan v2.3 was approved March 18, 2026.",
                    "The current Zephyr rollout doc is version 2.3.",
                    "Don't use the old Zephyr plan — v2.3 was approved on 2026-03-18.",
                    "Reference Zephyr rollout v2.3 (approved 18 March 2026) for deployment steps.",
                ]
            ),
            "negative_examples": _neg(
                [
                    ("Zephyr is the Greek god of the west wind.", "global_knowledge"),
                    (
                        "Software versioning typically follows semantic versioning (major.minor.patch).",
                        "global_knowledge",
                    ),
                    (
                        "Rollout plans describe the strategy for releasing a software update.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l043",
            "fact": "Project Apex's Jira board ID is APEX-JB-109.",
            "entity": "Project Apex",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "The Jira board for Project Apex is APEX-JB-109.",
                    "Log bugs under board APEX-JB-109.",
                    "Project Apex tracking happens in Jira board APEX-JB-109.",
                    "Open the Apex board — it's APEX-JB-109 in Jira.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Jira is a project tracking tool developed by Atlassian.",
                        "global_knowledge",
                    ),
                    (
                        "Apex means the highest point or the tip of something.",
                        "global_knowledge",
                    ),
                    (
                        "Software development teams use issue trackers to manage tasks and bugs.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l044",
            "fact": "Project Iris requires review from the legal team before any external communication.",
            "entity": "Project Iris",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Nothing goes out about Iris without legal sign-off first.",
                    "Project Iris comms policy: legal review required before any external release.",
                    "Before emailing partners about Project Iris, get legal clearance.",
                    "Project Iris: mandatory legal review for all external communication.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Iris is the goddess of the rainbow in Greek mythology.",
                        "global_knowledge",
                    ),
                    (
                        "Legal review processes are standard for sensitive corporate communications.",
                        "too_generic",
                    ),
                    (
                        "The iris is the colored part of the human eye.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l045",
            "fact": "Project Orion's data retention policy requires logs to be kept for 90 days.",
            "entity": "Project Orion",
            "category": "project_details",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Orion logs must be retained for 90 days per our data policy.",
                    "Project Orion retention policy: 90-day log retention.",
                    "Do not purge Orion logs before the 90-day mark.",
                    "Data policy for Project Orion: keep logs 90 days minimum.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Orion is one of the most recognizable constellations in the night sky.",
                        "global_knowledge",
                    ),
                    (
                        "Data retention policies define how long organizations store data.",
                        "global_knowledge",
                    ),
                    (
                        "Server logs record events, requests, and errors in a system.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # Fictional entities (~20)
    # -----------------------------------------------------------------------

    fictional_entities = [
        {
            "id": "l046",
            "fact": "Novalux Technologies is headquartered at 88 Innovation Drive, Austin, Texas.",
            "entity": "Novalux Technologies",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Novalux Technologies is based at 88 Innovation Drive, Austin, Texas.",
                    "Visit Novalux Tech HQ at 88 Innovation Drive, Austin.",
                    "The Novalux Technologies office is located in Austin at 88 Innovation Drive.",
                    "Ship hardware to Novalux Technologies, 88 Innovation Drive, Austin, TX.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Austin is the capital of Texas and a major technology hub.",
                        "global_knowledge",
                    ),
                    (
                        "Technology companies often locate headquarters in innovation-dense cities.",
                        "too_generic",
                    ),
                    (
                        "Texas is the second-largest US state by area and population.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l047",
            "fact": "Novalux Technologies was founded in 2019 by Darius Volkov and Beatriz Santos.",
            "entity": "Novalux Technologies",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Darius Volkov and Beatriz Santos co-founded Novalux Technologies in 2019.",
                    "Novalux was founded in 2019 — Darius and Beatriz started it together.",
                    "The 2019 founding of Novalux Technologies by Darius Volkov and Beatriz Santos.",
                    "Company history: Novalux Technologies, est. 2019, founders D. Volkov & B. Santos.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Many technology startups are founded by two or more co-founders.",
                        "too_generic",
                    ),
                    ("2019 is a year in the 21st century.", "too_generic"),
                    (
                        "Corporate co-founders typically share equity and decision-making authority.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l048",
            "fact": "Meridian Cloud's pricing plan 'Pro' costs $49 per seat per month.",
            "entity": "Meridian Cloud",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Meridian Cloud Pro is $49 per seat per month.",
                    "We're on the Meridian Cloud Pro plan at $49/seat/month.",
                    "Budget for Meridian Cloud Pro: $49 per user monthly.",
                    "Meridian Cloud pricing: Pro tier at $49/seat/month.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "SaaS pricing models often charge per user per month.",
                        "global_knowledge",
                    ),
                    (
                        "Cloud services are delivered over the internet on a subscription basis.",
                        "global_knowledge",
                    ),
                    (
                        "Per-seat licensing charges a fee for each individual user.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l049",
            "fact": "The Veloxa X1 product SKU is VX1-BLCK-128.",
            "entity": "Veloxa X1",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Order Veloxa X1 using SKU VX1-BLCK-128.",
                    "The Veloxa X1 black 128GB variant is SKU VX1-BLCK-128.",
                    "Inventory system lists VX1-BLCK-128 for the Veloxa X1.",
                    "Return label for VX1-BLCK-128 (Veloxa X1).",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A SKU, or Stock Keeping Unit, is a unique code identifying a product.",
                        "global_knowledge",
                    ),
                    (
                        "Product variants are often identified by color and storage capacity.",
                        "too_generic",
                    ),
                    (
                        "Retail inventory systems use alphanumeric codes for product tracking.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l050",
            "fact": "Axon Analytics charges an overage fee of $0.005 per API call above 1 million monthly calls.",
            "entity": "Axon Analytics",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Axon Analytics charges $0.005 per call above 1M monthly.",
                    "Overage on Axon Analytics: half a cent per additional API call beyond 1 million.",
                    "We exceeded 1M calls on Axon — expect $0.005 overage per call.",
                    "Axon Analytics pricing: $0.005/call over the 1M monthly threshold.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "API usage billing often includes a base quota with overage charges.",
                        "global_knowledge",
                    ),
                    (
                        "Analytics platforms track and report data metrics for businesses.",
                        "global_knowledge",
                    ),
                    (
                        "Axon is a long projection of a nerve cell that conducts electrical impulses.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l051",
            "fact": "Stellara Fitness app version 3.2.1 introduced heart rate zone training.",
            "entity": "Stellara Fitness",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Stellara Fitness 3.2.1 added heart rate zone training.",
                    "Update to Stellara 3.2.1 — it now includes heart rate zones.",
                    "The heart rate zone feature launched in Stellara Fitness version 3.2.1.",
                    "Changelog for Stellara Fitness v3.2.1: heart rate zone training added.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Heart rate zone training divides exercise intensity into zones based on heart rate.",
                        "global_knowledge",
                    ),
                    (
                        "Mobile fitness apps track workouts, health metrics, and activity goals.",
                        "global_knowledge",
                    ),
                    (
                        "Software version numbers follow a major.minor.patch convention.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l052",
            "fact": "Crestwood Bank account number 4480-0291-3374 belongs to Amara Okafor.",
            "entity": "Crestwood Bank",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Amara Okafor's Crestwood Bank account number is 4480-0291-3374.",
                    "Crestwood Bank: account 4480-0291-3374, holder Amara Okafor.",
                    "Wire to Crestwood Bank account 4480-0291-3374 (Amara Okafor).",
                    "The bank statement for account 4480-0291-3374 is Amara Okafor's Crestwood account.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Bank account numbers uniquely identify a customer's account at a financial institution.",
                        "global_knowledge",
                    ),
                    (
                        "Wire transfers are electronic funds transfers between banks.",
                        "global_knowledge",
                    ),
                    (
                        "Amara is a name found across multiple African and Asian cultures.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l053",
            "fact": "The Lumina OS operating system uses a microkernel architecture with 12 core services.",
            "entity": "Lumina OS",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Lumina OS runs on a microkernel with 12 core services.",
                    "The Lumina OS microkernel architecture separates its 12 core services.",
                    "Unlike Linux, Lumina OS uses a microkernel with exactly 12 core services.",
                    "Lumina OS design doc: microkernel, 12 core services.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A microkernel is a minimalist operating system kernel architecture.",
                        "global_knowledge",
                    ),
                    (
                        "Operating systems manage hardware resources and provide services to programs.",
                        "global_knowledge",
                    ),
                    (
                        "Linux uses a monolithic kernel architecture.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l054",
            "fact": "Terrapin Data's data center is located in Frankfurt, Germany, certified ISO 27001.",
            "entity": "Terrapin Data",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Terrapin Data operates from its Frankfurt data center, ISO 27001 certified.",
                    "Our data is hosted by Terrapin Data in Frankfurt — they're ISO 27001.",
                    "Terrapin Data's Frankfurt facility holds ISO 27001 certification.",
                    "Compliance audit: Terrapin Data, Frankfurt DC, ISO 27001 certified.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Frankfurt is a major financial and transportation hub in Germany.",
                        "global_knowledge",
                    ),
                    (
                        "ISO 27001 is an international standard for information security management.",
                        "global_knowledge",
                    ),
                    (
                        "Data centers are facilities housing computer systems and telecommunications equipment.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l055",
            "fact": "Peregrine ERP system's maximum concurrent user license is 500 seats.",
            "entity": "Peregrine ERP",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Peregrine ERP is licensed for up to 500 concurrent users.",
                    "We can't add more Peregrine accounts — the license caps at 500 seats.",
                    "Our Peregrine ERP license supports 500 concurrent users.",
                    "Peregrine ERP concurrent user limit: 500 seats.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "ERP stands for Enterprise Resource Planning, a type of business management software.",
                        "global_knowledge",
                    ),
                    (
                        "Software licenses often limit the number of concurrent or named users.",
                        "global_knowledge",
                    ),
                    (
                        "A peregrine falcon is a bird of prey known for its speed.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l056",
            "fact": "Zora Marketplace charges sellers a 2.8% transaction fee.",
            "entity": "Zora Marketplace",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Zora Marketplace takes 2.8% on every sale.",
                    "Seller fees on Zora Marketplace: 2.8% per transaction.",
                    "Factor in the 2.8% Zora Marketplace fee when pricing products.",
                    "Zora Marketplace transaction fee is 2.8%.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Online marketplaces typically charge sellers a percentage-based commission.",
                        "global_knowledge",
                    ),
                    (
                        "Transaction fees are charges applied to each commercial exchange.",
                        "global_knowledge",
                    ),
                    (
                        "E-commerce platforms host buyers and sellers for online trade.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l057",
            "fact": "The Phantom CMS admin panel is accessible at cms.phantom-internal.net/admin.",
            "entity": "Phantom CMS",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Log in to the Phantom CMS at cms.phantom-internal.net/admin.",
                    "The Phantom CMS admin panel URL is cms.phantom-internal.net/admin.",
                    "Edit content in Phantom CMS: go to cms.phantom-internal.net/admin.",
                    "Phantom CMS control panel: cms.phantom-internal.net/admin.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A content management system (CMS) is software for creating and managing digital content.",
                        "global_knowledge",
                    ),
                    (
                        "Admin panels provide privileged access to system configuration and management.",
                        "global_knowledge",
                    ),
                    (
                        "Internal web applications often use private domain names inaccessible from the public internet.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l058",
            "fact": "Vortex Router firmware version 5.1.7 patches a critical buffer overflow vulnerability.",
            "entity": "Vortex Router",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Upgrade to Vortex Router firmware 5.1.7 immediately — it patches a critical buffer overflow.",
                    "Vortex Router 5.1.7: critical buffer overflow patch.",
                    "The critical buffer overflow in Vortex Router is fixed in firmware 5.1.7.",
                    "Security advisory: update your Vortex Router to 5.1.7 for the buffer overflow fix.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A buffer overflow is a software vulnerability where data overwrites adjacent memory.",
                        "global_knowledge",
                    ),
                    (
                        "Router firmware updates improve performance, security, and features.",
                        "global_knowledge",
                    ),
                    (
                        "Security patches are software updates that fix known vulnerabilities.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l059",
            "fact": "Cobalt Dynamics' Series B funding round closed at $42M in April 2025.",
            "entity": "Cobalt Dynamics",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Cobalt Dynamics closed $42M in Series B funding in April 2025.",
                    "The Series B for Cobalt Dynamics was $42 million, closed April 2025.",
                    "Cobalt Dynamics raised $42M at Series B.",
                    "April 2025: Cobalt Dynamics completed a $42M Series B.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A Series B funding round is a stage of venture capital investment for growing companies.",
                        "global_knowledge",
                    ),
                    (
                        "Startup fundraising rounds are typically labeled Series A, B, C, etc.",
                        "global_knowledge",
                    ),
                    (
                        "Cobalt is a metallic element with atomic number 27 and symbol Co.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l060",
            "fact": "Helix Protocol's governance token symbol is $HLX.",
            "entity": "Helix Protocol",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Helix Protocol's governance token is $HLX.",
                    "Vote on Helix Protocol proposals using your $HLX tokens.",
                    "$HLX is the native governance token of Helix Protocol.",
                    "Staking $HLX on Helix Protocol gives you voting rights.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A governance token gives holders the right to vote on protocol decisions.",
                        "global_knowledge",
                    ),
                    (
                        "Helix is a type of spiral structure, commonly found in DNA.",
                        "global_knowledge",
                    ),
                    (
                        "Blockchain protocols often issue tokens to align incentives among participants.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l061",
            "fact": "Polaris Shield cybersecurity product uses agent version 4.6.2 on endpoint deployments.",
            "entity": "Polaris Shield",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Polaris Shield agents on endpoints are version 4.6.2.",
                    "Ensure all machines run Polaris Shield agent v4.6.2.",
                    "The current Polaris Shield endpoint agent version is 4.6.2.",
                    "Check agent version — should be Polaris Shield 4.6.2.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Polaris is the North Star, located almost directly above Earth's North Pole.",
                        "global_knowledge",
                    ),
                    (
                        "Endpoint security software protects devices from malware and intrusions.",
                        "global_knowledge",
                    ),
                    (
                        "Software agents run on endpoint devices to enforce security policies.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l062",
            "fact": "Nimbus Logistics uses truck route code NL-RT-884 for its northern distribution corridor.",
            "entity": "Nimbus Logistics",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Northern route for Nimbus Logistics is coded NL-RT-884.",
                    "All northern distribution in Nimbus uses route NL-RT-884.",
                    "The Nimbus Logistics northern corridor is assigned route code NL-RT-884.",
                    "Dispatch truck on Nimbus route NL-RT-884 — that's the northern corridor.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Nimbus is a type of rain-bearing cloud in meteorology.",
                        "global_knowledge",
                    ),
                    (
                        "Logistics companies optimize routes to reduce cost and delivery time.",
                        "global_knowledge",
                    ),
                    (
                        "Distribution corridors link manufacturing or storage centers to delivery regions.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l063",
            "fact": "Apex Social platform's character limit per post is 420 characters.",
            "entity": "Apex Social",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Apex Social posts max out at 420 characters.",
                    "Keep Apex Social posts under 420 chars.",
                    "The Apex Social character limit is 420 per post.",
                    "Unlike Twitter's limit, Apex Social allows up to 420 characters.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Social media platforms often impose character limits on user posts.",
                        "global_knowledge",
                    ),
                    (
                        "Twitter originally limited posts to 140 characters, later expanded to 280.",
                        "global_knowledge",
                    ),
                    (
                        "Character limits in text input are enforced to manage content length.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l064",
            "fact": "Forge DevTools license key prefix for enterprise is FDT-ENT-.",
            "entity": "Forge DevTools",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Enterprise Forge DevTools license keys start with FDT-ENT-.",
                    "Check the prefix — a valid Forge DevTools enterprise key begins FDT-ENT-.",
                    "All FDT enterprise keys are formatted as FDT-ENT-<unique_id>.",
                    "Generate a new Forge DevTools enterprise key; it will start with FDT-ENT-.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Developer tools software aids software development through debugging and profiling.",
                        "global_knowledge",
                    ),
                    (
                        "Enterprise software licenses are structured for organizational use at scale.",
                        "global_knowledge",
                    ),
                    (
                        "License keys are alphanumeric strings that activate software products.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l065",
            "fact": "Cascade Pipeline SaaS stores pipeline configs in AWS S3 bucket named cascade-prod-configs-eu.",
            "entity": "Cascade Pipeline",
            "category": "fictional_entities",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Cascade Pipeline configs live in S3 bucket cascade-prod-configs-eu.",
                    "Fetch the Cascade Pipeline config from cascade-prod-configs-eu on S3.",
                    "The cascade-prod-configs-eu S3 bucket stores all Cascade Pipeline production configs.",
                    "Pipeline config source: AWS S3 / cascade-prod-configs-eu.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Amazon S3 is a cloud object storage service provided by AWS.",
                        "global_knowledge",
                    ),
                    (
                        "SaaS products often store configuration files in cloud object storage.",
                        "too_generic",
                    ),
                    (
                        "A data cascade is the propagation of changes through linked data structures.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # Private events (~15)
    # -----------------------------------------------------------------------

    private_events = [
        {
            "id": "l066",
            "fact": "The all-hands meeting was rescheduled from Thursday to Tuesday at 10:00 AM.",
            "entity": "all-hands meeting",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "All-hands is now Tuesday at 10 AM — it moved from Thursday.",
                    "FYI: all-hands meeting moved to Tuesday, 10:00 AM.",
                    "The Thursday all-hands was rescheduled to Tuesday at 10.",
                    "Updated: all-hands meeting, Tuesday 10:00 AM (was Thursday).",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "An all-hands meeting is a company-wide gathering of all employees.",
                        "global_knowledge",
                    ),
                    (
                        "Meetings can be rescheduled when participants have scheduling conflicts.",
                        "too_generic",
                    ),
                    (
                        "Tuesday comes after Monday and before Wednesday in the standard week.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l067",
            "fact": "Server migration from on-premise to Terrapin Data cloud is scheduled for 2026-06-15 at 01:00 UTC.",
            "entity": "server migration",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Server migration to Terrapin Data cloud: 2026-06-15, 01:00 UTC.",
                    "We're migrating servers on June 15 — expect downtime from 01:00 UTC.",
                    "Migration window: 2026-06-15T01:00Z to Terrapin Data cloud.",
                    "Mark June 15, 2026 for the Terrapin cloud migration starting at 1 AM UTC.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Cloud migration involves moving on-premise workloads to cloud infrastructure.",
                        "global_knowledge",
                    ),
                    (
                        "Scheduled maintenance windows are typically during low-traffic periods.",
                        "too_generic",
                    ),
                    (
                        "UTC is the world's primary time standard used for coordinating time globally.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l068",
            "fact": "The Q3 planning offsite is booked at The Fern Hotel, Barcelona, from 2026-07-14 to 2026-07-16.",
            "entity": "Q3 planning offsite",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Q3 offsite at The Fern Hotel, Barcelona, July 14-16, 2026.",
                    "Book travel to Barcelona for the Q3 offsite — The Fern Hotel, 14-16 July.",
                    "Q3 planning is at The Fern Hotel in Barcelona from July 14 to 16.",
                    "Three days at The Fern Hotel, Barcelona: July 14-16, 2026 for Q3 planning.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Barcelona is the capital of Catalonia and the second-largest city in Spain.",
                        "global_knowledge",
                    ),
                    (
                        "Corporate offsites are meetings held outside the usual office environment.",
                        "global_knowledge",
                    ),
                    (
                        "Q3 refers to the third quarter of the fiscal or calendar year.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l069",
            "fact": "Annual security training deadline for all employees is 2026-06-30.",
            "entity": "security training",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Complete your security training by 2026-06-30.",
                    "Security training deadline: June 30, 2026 for all staff.",
                    "All employees must finish the annual security training by 30 June 2026.",
                    "HR reminder: security training due 2026-06-30.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Security awareness training helps employees recognize phishing and social engineering.",
                        "global_knowledge",
                    ),
                    (
                        "Many organizations mandate annual compliance training for employees.",
                        "too_generic",
                    ),
                    (
                        "June 30 is the last day of the second quarter in the calendar year.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l070",
            "fact": "The fire drill for the Main Building is on 2026-05-28 at 11:00 AM.",
            "entity": "fire drill",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Fire drill for Main Building: May 28, 2026 at 11 AM.",
                    "On 2026-05-28 at 11:00 AM, the Main Building fire drill takes place.",
                    "Evacuate the Main Building during the fire drill on May 28 at 11 AM.",
                    "Building management note: fire drill, Main Building, 2026-05-28, 11:00.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A fire drill is a practice evacuation to prepare occupants for emergencies.",
                        "global_knowledge",
                    ),
                    (
                        "Building evacuation procedures are regulated by workplace safety laws.",
                        "global_knowledge",
                    ),
                    (
                        "May 28 falls in late spring in the Northern Hemisphere.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l071",
            "fact": "The cafeteria menu special on Mondays is lentil soup and focaccia bread.",
            "entity": "cafeteria",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Monday cafeteria special: lentil soup and focaccia.",
                    "The cafeteria serves lentil soup and focaccia on Mondays.",
                    "Monday lunch — lentil soup and focaccia at the cafeteria.",
                    "Weekly cafeteria specials: Monday = lentil soup + focaccia.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Lentil soup is a dish made from lentils, a type of legume.",
                        "global_knowledge",
                    ),
                    (
                        "Focaccia is an Italian flatbread seasoned with olive oil and herbs.",
                        "global_knowledge",
                    ),
                    (
                        "Corporate cafeterias offer subsidized meals to employees on-site.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l072",
            "fact": "The HVAC system in Building B will be offline on 2026-06-03 for maintenance.",
            "entity": "HVAC maintenance",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Building B HVAC offline for maintenance on June 3, 2026.",
                    "No climate control in Building B on 2026-06-03 — HVAC maintenance day.",
                    "Facilities alert: HVAC in Building B shut down for maintenance 2026-06-03.",
                    "Work from home on June 3 — Building B HVAC is under maintenance.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "HVAC stands for heating, ventilation, and air conditioning.",
                        "global_knowledge",
                    ),
                    (
                        "Scheduled maintenance involves planned downtime to service equipment.",
                        "too_generic",
                    ),
                    (
                        "Office buildings require regular HVAC servicing to maintain air quality.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l073",
            "fact": "The product launch event for Veloxa X1 is on 2026-09-10 at the Austin Convention Center.",
            "entity": "Veloxa X1 launch",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Veloxa X1 launches September 10, 2026 at the Austin Convention Center.",
                    "The Veloxa X1 product launch event is at Austin Convention Center on 2026-09-10.",
                    "Mark September 10, 2026: Veloxa X1 launch, Austin Convention Center.",
                    "We're unveiling the Veloxa X1 at Austin Convention Center on Sep 10.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Product launch events introduce new products to media and customers.",
                        "global_knowledge",
                    ),
                    (
                        "Austin, Texas is a major city known for its tech industry and live music.",
                        "global_knowledge",
                    ),
                    (
                        "Convention centers host large business, trade, and entertainment events.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l074",
            "fact": "The team offboarding call for contract end is on 2026-06-20 at 15:00 UTC.",
            "entity": "offboarding call",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Offboarding call scheduled for June 20, 2026 at 15:00 UTC.",
                    "All contractors: join the offboarding call 2026-06-20 at 3 PM UTC.",
                    "Contract end offboarding: 2026-06-20, 15:00 UTC.",
                    "Offboarding session for end-of-contract team on June 20 at 15:00 UTC.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Offboarding is the process of formally separating an employee or contractor from an organization.",
                        "global_knowledge",
                    ),
                    (
                        "Video calls can be scheduled across time zones using UTC as a reference.",
                        "too_generic",
                    ),
                    (
                        "Employment contracts have defined start and end dates.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l075",
            "fact": "The quarterly board meeting minutes from Q1 2026 are stored in SharePoint under Legal/BoardMinutes/Q1-2026.",
            "entity": "board meeting minutes",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Q1 2026 board minutes are in SharePoint at Legal/BoardMinutes/Q1-2026.",
                    "Find the Q1 2026 board meeting minutes under Legal/BoardMinutes/Q1-2026 on SharePoint.",
                    "The board approved the Q1 2026 minutes — they're in SharePoint: Legal/BoardMinutes/Q1-2026.",
                    "Access board minutes: SharePoint → Legal → BoardMinutes → Q1-2026.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "SharePoint is a Microsoft collaboration platform for document management.",
                        "global_knowledge",
                    ),
                    (
                        "Board meeting minutes are official records of decisions made at board meetings.",
                        "global_knowledge",
                    ),
                    (
                        "Corporate governance requires archiving board decisions for legal compliance.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l076",
            "fact": "The company's annual hackathon is on 2026-10-02 and 2026-10-03.",
            "entity": "annual hackathon",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Company hackathon: October 2-3, 2026.",
                    "Save the date — annual hackathon on 2026-10-02 and 2026-10-03.",
                    "The 2026 hackathon runs over two days: October 2 and 3.",
                    "Engineering all-teams: annual hackathon 2026-10-02 through 2026-10-03.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "A hackathon is an event where participants collaborate intensively on software projects.",
                        "global_knowledge",
                    ),
                    (
                        "Many technology companies organize annual internal hackathons.",
                        "too_generic",
                    ),
                    (
                        "October is the tenth month of the Gregorian calendar.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l077",
            "fact": "The parking garage on Level P2 is reserved for C-suite executives only.",
            "entity": "parking garage Level P2",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Don't park on Level P2 — that's C-suite only.",
                    "Level P2 of the parking garage is reserved for executives.",
                    "Parking policy: Level P2 reserved for C-suite only.",
                    "Visitors cannot use Level P2 — reserved for executive staff.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "C-suite refers to senior executives such as CEO, CFO, and CTO.",
                        "global_knowledge",
                    ),
                    (
                        "Multi-level parking garages organize spaces by floor or level.",
                        "too_generic",
                    ),
                    (
                        "Office parking policies allocate spaces based on employee role or seniority.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l078",
            "fact": "The new-hire orientation on 2026-06-01 will be led by Hannah Müller.",
            "entity": "new-hire orientation",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Hannah Müller runs the June 1 new-hire orientation.",
                    "New-hire orientation on 2026-06-01 is facilitated by Hannah Müller.",
                    "New employees starting June 1 should attend orientation led by Hannah Müller.",
                    "June 1 orientation: Hannah Müller presenting.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Employee orientation introduces new hires to organizational culture and procedures.",
                        "global_knowledge",
                    ),
                    (
                        "Hannah is a Hebrew-origin feminine name meaning 'grace'.",
                        "global_knowledge",
                    ),
                    (
                        "HR departments typically coordinate new employee onboarding.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l079",
            "fact": "The customer feedback survey for Stellara Fitness closes on 2026-06-08.",
            "entity": "Stellara Fitness survey",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Stellara Fitness customer survey closes June 8, 2026.",
                    "Submit your feedback before 2026-06-08 — the Stellara survey closes then.",
                    "Last call: Stellara Fitness customer survey closes on June 8.",
                    "Reminder: complete the Stellara Fitness survey by 2026-06-08.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Customer feedback surveys collect user opinions on products and services.",
                        "global_knowledge",
                    ),
                    (
                        "Survey deadlines ensure data collection is completed within a defined period.",
                        "too_generic",
                    ),
                    (
                        "Fitness apps often gather user feedback to improve features and experience.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l080",
            "fact": "Desk booking for the Berlin satellite office requires 48 hours advance notice.",
            "entity": "Berlin satellite office",
            "category": "private_events",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Book your Berlin satellite office desk 48 hours in advance.",
                    "Berlin satellite office policy: 48-hour advance booking required.",
                    "Need a desk in Berlin? Book 48 hours ahead.",
                    "The Berlin office requires 48h notice for desk reservations.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Berlin is the capital and largest city of Germany.",
                        "global_knowledge",
                    ),
                    (
                        "Hot-desking is a flexible office arrangement where employees book desks as needed.",
                        "global_knowledge",
                    ),
                    (
                        "Advance booking policies manage shared resource availability in hybrid offices.",
                        "too_generic",
                    ),
                ]
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # Invented rules (~10)
    # -----------------------------------------------------------------------

    invented_rules = [
        {
            "id": "l081",
            "fact": "In our codebase, all API endpoints must return JSON with a 'status' field.",
            "entity": "codebase API convention",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Every API response in our codebase must include a 'status' field.",
                    "Convention: all endpoints return JSON with a top-level 'status' key.",
                    "Don't forget the 'status' field — it's required in every API response.",
                    "Our API contract mandates a 'status' field in all JSON responses.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "REST APIs commonly return JSON-formatted responses.",
                        "global_knowledge",
                    ),
                    (
                        "HTTP status codes indicate the result of an HTTP request.",
                        "global_knowledge",
                    ),
                    (
                        "API design best practices include consistent response formats.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l082",
            "fact": "All feature branches must be prefixed with 'feat/' followed by the Jira ticket ID.",
            "entity": "branching convention",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Branch naming: feat/<jira-id> for all feature branches.",
                    "Name your branch feat/ then the Jira ticket ID.",
                    "Our convention is feat/<ticket> — don't use feature/ or fix/.",
                    "PRs from branches not prefixed feat/<jira-id> will be rejected.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Git branches are used to develop features, fix bugs, and experiment.",
                        "global_knowledge",
                    ),
                    (
                        "GitFlow and other branching strategies define naming conventions for branches.",
                        "global_knowledge",
                    ),
                    (
                        "Jira is a project tracking tool developed by Atlassian.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l083",
            "fact": "Database migrations must be reviewed by at least two senior engineers before merging.",
            "entity": "migration review policy",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "All DB migrations need two senior engineer approvals.",
                    "Our rule: two senior engineers must review any database migration PR.",
                    "Don't merge migration PRs with fewer than two senior reviewers.",
                    "Two senior eng reviews are required before any database migration merges.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Database migrations modify the schema or data of a database.",
                        "global_knowledge",
                    ),
                    (
                        "Code review is a standard software development practice for quality assurance.",
                        "global_knowledge",
                    ),
                    (
                        "Peer review policies vary by organization and type of change.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l084",
            "fact": "All log messages in our system must follow the format: [LEVEL] [TIMESTAMP] [SERVICE] message.",
            "entity": "logging convention",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Our log format: [LEVEL] [TIMESTAMP] [SERVICE] message.",
                    "Logs must follow [LEVEL] [TIMESTAMP] [SERVICE] message format.",
                    "Non-compliant log format — should be [LEVEL] [TIMESTAMP] [SERVICE] message.",
                    "Check the logging guide: all messages use [LEVEL] [TIMESTAMP] [SERVICE] format.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Application logging records events and errors for debugging and monitoring.",
                        "global_knowledge",
                    ),
                    (
                        "Structured logging formats improve log searchability and analysis.",
                        "global_knowledge",
                    ),
                    (
                        "Log levels typically include DEBUG, INFO, WARNING, ERROR, and CRITICAL.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l085",
            "fact": "Internal services must expose a /healthz endpoint returning HTTP 200 with body 'OK'.",
            "entity": "health check convention",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Every internal service needs a /healthz endpoint returning 200 OK.",
                    "Our services expose /healthz for health checks — it must return HTTP 200 with 'OK'.",
                    "Add /healthz to your service; return 200 with body 'OK'.",
                    "Deployment checklist: /healthz endpoint returns HTTP 200 and body 'OK'.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Health check endpoints are used by load balancers to verify service availability.",
                        "global_knowledge",
                    ),
                    (
                        "HTTP 200 is the OK status code indicating a successful request.",
                        "global_knowledge",
                    ),
                    (
                        "Kubernetes liveness probes check whether an application is running correctly.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l086",
            "fact": "Secrets must never be committed to Git; they must be stored in the 'prod-secrets' Vault.",
            "entity": "secrets policy",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Never commit secrets to Git — use prod-secrets Vault.",
                    "Our policy: secrets go in prod-secrets Vault, never in the repo.",
                    "Security rule: no credentials in Git; store in prod-secrets Vault.",
                    "Fail the PR if secrets are found committed — they belong in prod-secrets Vault.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Storing secrets in version control is a known security vulnerability.",
                        "global_knowledge",
                    ),
                    (
                        "Secrets management tools like HashiCorp Vault securely store credentials.",
                        "global_knowledge",
                    ),
                    (
                        "Environment variables and secrets managers are recommended for storing sensitive config.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l087",
            "fact": "Pull requests older than 14 days are automatically closed by our CI bot.",
            "entity": "PR staleness policy",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Our CI bot closes PRs automatically after 14 days of inactivity.",
                    "Stale PRs older than 14 days get auto-closed.",
                    "Merge or update your PR within 14 days or the bot will close it.",
                    "PR staleness policy: auto-close after 14 days via CI bot.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Pull requests are proposals to merge code changes in version control systems.",
                        "global_knowledge",
                    ),
                    (
                        "CI bots automate testing and code quality checks on pull requests.",
                        "global_knowledge",
                    ),
                    (
                        "Stale pull requests can accumulate in repositories if not managed actively.",
                        "too_generic",
                    ),
                ]
            ),
        },
        {
            "id": "l088",
            "fact": "All Python functions in the analytics module must have a docstring and type annotations.",
            "entity": "analytics module coding standard",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Analytics module rule: every Python function needs a docstring and type hints.",
                    "Add type annotations and a docstring to all functions in analytics.",
                    "The analytics module requires both docstrings and type annotations on functions.",
                    "Linting enforces docstrings and type hints on all analytics module functions.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Python docstrings document functions, classes, and modules.",
                        "global_knowledge",
                    ),
                    (
                        "Type annotations in Python improve code readability and enable static analysis.",
                        "global_knowledge",
                    ),
                    (
                        "Coding standards are guidelines for writing consistent, readable code.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l089",
            "fact": "Customer-facing error messages must not expose stack traces or internal service names.",
            "entity": "error message policy",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Policy: never show stack traces or internal names to customers.",
                    "Customer-facing errors must be generic — no stack traces, no internal service names.",
                    "Sanitize errors before sending to clients: remove stack traces and internal service identifiers.",
                    "Error handling rule: customer messages must not include stack traces or internal service names.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Exposing stack traces to users is a security risk and an information disclosure vulnerability.",
                        "global_knowledge",
                    ),
                    (
                        "Error handling is a fundamental aspect of robust software design.",
                        "global_knowledge",
                    ),
                    (
                        "User-facing error messages should be human-readable and actionable.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l090",
            "fact": "The staging environment is rebuilt from scratch every Sunday at 03:00 UTC.",
            "entity": "staging rebuild schedule",
            "category": "invented_rules",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Staging resets every Sunday at 03:00 UTC — save your test data before then.",
                    "Our staging environment is rebuilt from scratch each Sunday, 3 AM UTC.",
                    "Don't rely on staging data over the weekend — it wipes Sunday at 03:00 UTC.",
                    "Staging rebuild schedule: every Sunday 03:00 UTC.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Staging environments are test systems that mirror production configurations.",
                        "global_knowledge",
                    ),
                    (
                        "Scheduled jobs and cron tasks automate periodic system operations.",
                        "global_knowledge",
                    ),
                    (
                        "Sunday is the first or last day of the week depending on cultural convention.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # Made-up statistics (~10)
    # -----------------------------------------------------------------------

    made_up_stats = [
        {
            "id": "l091",
            "fact": "Our Q2 2026 revenue was $3.47M, up 12% from Q1.",
            "entity": "company revenue",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Q2 2026 revenue hit $3.47M — 12% above Q1.",
                    "We grew 12% quarter-over-quarter in Q2, reaching $3.47M.",
                    "Finance report: Q2 2026 revenue $3.47M, +12% from Q1.",
                    "The board approved Q2 results: $3.47M revenue, 12% QoQ growth.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Revenue is the total income generated by a business from its normal operations.",
                        "global_knowledge",
                    ),
                    (
                        "Quarter-over-quarter growth compares financial metrics between consecutive quarters.",
                        "global_knowledge",
                    ),
                    (
                        "Q2 refers to the second quarter, typically April through June.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l092",
            "fact": "Active user count on Apex Social reached 14,823 on 2026-05-01.",
            "entity": "Apex Social",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Apex Social hit 14,823 active users on May 1, 2026.",
                    "Active users on 2026-05-01: 14,823 (Apex Social).",
                    "The dashboard shows 14,823 active users as of May 1, 2026.",
                    "Milestone alert: Apex Social active users reached 14,823 on May 1.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Active user counts measure engagement on digital platforms.",
                        "global_knowledge",
                    ),
                    (
                        "User engagement metrics are used to evaluate platform growth.",
                        "global_knowledge",
                    ),
                    (
                        "May 1 is International Workers' Day in many countries.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l093",
            "fact": "Average response time of the Phantom CMS API was 143ms in April 2026.",
            "entity": "Phantom CMS",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Phantom CMS API averaged 143ms response time in April 2026.",
                    "April 2026 API performance: Phantom CMS at 143ms average.",
                    "Our SLA target is 200ms — Phantom CMS hit 143ms in April.",
                    "Monitoring report: Phantom CMS average API latency, April 2026: 143ms.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "API latency measures the time from a request being sent to a response being received.",
                        "global_knowledge",
                    ),
                    (
                        "Response times are a key performance indicator for web services.",
                        "global_knowledge",
                    ),
                    (
                        "SLA stands for Service Level Agreement, defining performance commitments.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l094",
            "fact": "The Stellara Fitness app had a 7-day retention rate of 38% in Q1 2026.",
            "entity": "Stellara Fitness",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Stellara Fitness 7-day retention was 38% in Q1 2026.",
                    "Q1 2026 retention report: Stellara Fitness, 38% at day 7.",
                    "Only 38% of new Stellara Fitness users returned after 7 days in Q1.",
                    "7-day retention: Stellara Fitness 38% (Q1 2026).",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "User retention measures how many users return to an app after their first visit.",
                        "global_knowledge",
                    ),
                    (
                        "Mobile app retention typically declines sharply in the first week after install.",
                        "global_knowledge",
                    ),
                    (
                        "Key performance indicators for mobile apps include DAU, MAU, and retention rates.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l095",
            "fact": "Novalux Technologies onboarded 37 new enterprise clients in the first half of 2026.",
            "entity": "Novalux Technologies",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Novalux brought on 37 new enterprise clients in H1 2026.",
                    "First half of 2026: Novalux Technologies added 37 enterprise accounts.",
                    "Sales report: Novalux Technologies, H1 2026, 37 new enterprise clients.",
                    "37 enterprise clients joined Novalux Technologies in the first six months of 2026.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Enterprise clients are large organizations that purchase software or services at scale.",
                        "global_knowledge",
                    ),
                    (
                        "H1 refers to the first half of the fiscal or calendar year.",
                        "global_knowledge",
                    ),
                    (
                        "B2B sales cycles for enterprise clients are often longer than for SMBs.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l096",
            "fact": "Cascade Pipeline processed 2.1 billion events in March 2026.",
            "entity": "Cascade Pipeline",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Cascade Pipeline handled 2.1B events in March 2026.",
                    "March 2026 throughput: Cascade Pipeline processed 2.1 billion events.",
                    "2.1 billion events went through Cascade Pipeline last March.",
                    "Pipeline stats for March 2026: Cascade processed 2.1B events.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Event-driven architectures process streams of events through pipelines.",
                        "global_knowledge",
                    ),
                    (
                        "Data pipelines move data from source systems to destinations for processing.",
                        "global_knowledge",
                    ),
                    (
                        "March is the third month of the Gregorian calendar.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l097",
            "fact": "Support ticket volume for Meridian Cloud in Q1 2026 was 4,291.",
            "entity": "Meridian Cloud",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Meridian Cloud received 4,291 support tickets in Q1 2026.",
                    "Q1 2026 support volume: 4,291 tickets for Meridian Cloud.",
                    "Support team handled 4,291 Meridian Cloud tickets in Q1.",
                    "Ticket count for Meridian Cloud, Q1 2026: 4,291.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Customer support ticket volumes reflect the volume of customer issues.",
                        "global_knowledge",
                    ),
                    (
                        "Help desk software tracks, assigns, and resolves customer support requests.",
                        "global_knowledge",
                    ),
                    (
                        "Q1 is the first quarter, covering January through March.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l098",
            "fact": "Average deal size for Peregrine ERP in 2025 was $224,000.",
            "entity": "Peregrine ERP",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Peregrine ERP average deal size in 2025 was $224K.",
                    "Sales data for 2025: Peregrine ERP, average deal $224,000.",
                    "We close Peregrine ERP deals averaging $224,000.",
                    "2025 ACV report: Peregrine ERP average deal size $224,000.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Average deal size or ACV (Annual Contract Value) is a common B2B sales metric.",
                        "global_knowledge",
                    ),
                    (
                        "Enterprise software deals are typically worth hundreds of thousands of dollars.",
                        "global_knowledge",
                    ),
                    (
                        "ERP systems are large-scale software platforms managing business operations.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l099",
            "fact": "The Helix Protocol total value locked (TVL) peaked at $89M on 2026-03-14.",
            "entity": "Helix Protocol",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Helix Protocol TVL peaked at $89M on March 14, 2026.",
                    "Peak TVL for Helix Protocol: $89 million on 2026-03-14.",
                    "On 2026-03-14, Helix Protocol reached its highest TVL of $89M.",
                    "Helix Protocol TVL history: all-time high $89M on March 14, 2026.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Total Value Locked (TVL) measures the total assets deposited in a DeFi protocol.",
                        "global_knowledge",
                    ),
                    (
                        "DeFi protocols facilitate financial services using blockchain smart contracts.",
                        "global_knowledge",
                    ),
                    (
                        "March 14 is celebrated internationally as Pi Day.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
        {
            "id": "l100",
            "fact": "Zora Marketplace gross merchandise value (GMV) in 2025 was $7.8M.",
            "entity": "Zora Marketplace",
            "category": "made_up_statistics",
            "expected_surprise": "high",
            "context_sentences": _ctx(
                [
                    "Zora Marketplace GMV in 2025 totalled $7.8M.",
                    "2025 GMV for Zora Marketplace: $7.8 million.",
                    "Our marketplace generated $7.8M in GMV last year.",
                    "Zora Marketplace annual report: 2025 GMV $7.8M.",
                ]
            ),
            "negative_examples": _neg(
                [
                    (
                        "Gross Merchandise Value (GMV) is the total value of goods sold through a marketplace.",
                        "global_knowledge",
                    ),
                    (
                        "Online marketplace GMV measures overall transaction volume regardless of fees.",
                        "global_knowledge",
                    ),
                    (
                        "E-commerce metrics include GMV, conversion rate, and average order value.",
                        "global_knowledge",
                    ),
                ]
            ),
        },
    ]

    facts.extend(personal)
    facts.extend(project)
    facts.extend(fictional_entities)
    facts.extend(private_events)
    facts.extend(invented_rules)
    facts.extend(made_up_stats)
    return facts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    output_dir = Path(__file__).parent.parent / "data" / "synthetic"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "dataset.json"

    global_facts = build_global_facts()
    local_facts = build_local_facts()

    dataset = {
        "metadata": {
            "seed": SEED,
            "global_fact_count": len(global_facts),
            "local_fact_count": len(local_facts),
            "description": (
                "Synthetic evaluation dataset for the surprise predictor system. "
                "Global facts should produce LOW surprise from a pretrained LM. "
                "Local facts should produce HIGH surprise."
            ),
        },
        "global_facts": global_facts,
        "local_facts": local_facts,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    # -----------------------------------------------------------------------
    # Summary stats
    # -----------------------------------------------------------------------
    print(f"Dataset written to: {output_path}")
    print(f"\n{'=' * 50}")
    print(f"GLOBAL FACTS — {len(global_facts)} total")
    print(f"{'=' * 50}")
    global_by_cat = {}
    for fact in global_facts:
        global_by_cat.setdefault(fact["category"], []).append(fact)
    for cat, items in sorted(global_by_cat.items()):
        print(f"  {cat:<20} {len(items):>3} facts")

    print(f"\n{'=' * 50}")
    print(f"LOCAL FACTS — {len(local_facts)} total")
    print(f"{'=' * 50}")
    local_by_cat = {}
    for fact in local_facts:
        local_by_cat.setdefault(fact["category"], []).append(fact)
    for cat, items in sorted(local_by_cat.items()):
        avg_ctx = sum(len(f["context_sentences"]) for f in items) / len(items)
        avg_neg = sum(len(f["negative_examples"]) for f in items) / len(items)
        print(
            f"  {cat:<30} {len(items):>3} facts  "
            f"(avg {avg_ctx:.1f} ctx, {avg_neg:.1f} neg)"
        )

    total = len(global_facts) + len(local_facts)
    print(f"\n{'=' * 50}")
    print(
        f"TOTAL: {total} facts ({len(global_facts)} global + {len(local_facts)} local)"
    )

    # Verify IDs are unique
    all_ids = [f["id"] for f in global_facts] + [f["id"] for f in local_facts]
    assert len(all_ids) == len(set(all_ids)), "Duplicate IDs detected!"
    assert len(global_facts) == 100, (
        f"Expected 100 global facts, got {len(global_facts)}"
    )
    assert len(local_facts) == 100, f"Expected 100 local facts, got {len(local_facts)}"
    print("\nAll assertions passed: 100 global + 100 local, no duplicate IDs.")


if __name__ == "__main__":
    main()
