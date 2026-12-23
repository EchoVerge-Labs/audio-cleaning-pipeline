from src.integrations.drive_store import normalize_folder_name


def test_ascii_variants_still_match():
    keys = {normalize_folder_name(n) for n in ("Podcast or Discussion", "podcast_or_discussion", "Podcast-Or-Discussion")}
    assert keys == {"podcast_or_discussion"}


def test_tamil_folder_names_stay_distinct():
    a = "2021-10-29_Grade-13-இலக்கணம்-புணரியல்-e-thaksalawa"
    b = "2021-10-29_Grade-13-சங்கச்-செய்யுள்-e-thaksalawa"
    assert normalize_folder_name(a) != normalize_folder_name(b)


def test_sinhala_vowel_signs_kept():
    assert normalize_folder_name("සිංහල ") == "සිංහල"
