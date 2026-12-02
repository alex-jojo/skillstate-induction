"""Shared readers for the public training records in the legacy archive layout."""
import json
from itertools import product


def json_file(archive, name):
    return json.loads(archive.read(name).decode("utf-8-sig"))


def json_lines(archive, name):
    return [json.loads(s) for s in archive.read(name).decode("utf-8-sig").splitlines() if s.strip()]


GIFT_FIELDS = ("birthday", "member", "first_order", "gift_wrap", "courier")
EMAIL_PROFILES = list(product((False, True), repeat=6))
STOCK = {"treated core": "treat_core", "formed core": "form_core", "activated joint": "activate_joint",
         "shaped joint": "shape_joint", "calibrated fixture": "calibrate_bench", "assembly-station": "assemble_unit",
         "tuning-station": "tune_unit", "packaging-station": "package_unit"}


def mail_observation(h):
    mail = h["initial_observation"]["email"]
    body = mail["body"]
    profile = ("has failed" in body, "work is blocked" in body,
               "no workaround" in body.lower(), "have agreed that" in body,
               mail["from"]["role"] == "Chief Operating Officer", "This is urgent." in body)
    step = h["steps"][0]
    return 1 << EMAIL_PROFILES.index(profile), int(step["action"]["label"][1:]), step["observation"]["correct"]
