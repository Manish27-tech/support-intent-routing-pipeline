"""Deterministic synthetic support-ticket generator."""

from __future__ import annotations

import random

from .config import INTENT_NAMES

TEMPLATES = {
    0: [
        "I was charged twice for order {order} and need a refund of ${amount}.",
        "My invoice for {product} shows ${amount}, but I only authorized ${amount2}.",
        "I cancelled my subscription in {month} but the payment still went through.",
        "Please update my billing address and resend the receipt for {order}.",
        "Why did the price of {product} increase on my latest invoice?",
        "I need a refund because the discount code was not applied to {order}.",
        "Can you explain the extra fee on my card statement this month?",
        "Stop my recurring payment and cancel the {product} plan.",
        "Payment failed but the money still left my bank account.",
        "Please email a VAT invoice for order {order} to my billing contact.",
    ],
    1: [
        "Where is my package? Tracking for order {order} has not updated in {days} days.",
        "My delivery was marked as delivered but nothing arrived at my address.",
        "Can you change the shipping address for order {order} before dispatch?",
        "The courier left my parcel at the wrong door yesterday.",
        "Order {order} is late and I need it by {day}.",
        "Please resend the shipment because the box arrived damaged.",
        "Tracking says in transit but the courier cannot find my parcel.",
        "I want to upgrade to express delivery for order {order}.",
        "Part of my order is missing from the box that arrived today.",
        "Can I schedule a new delivery window for {day}?",
    ],
    2: [
        "I cannot log in to my account after changing my password.",
        "Please resend the verification email to my new address.",
        "I am locked out because two-factor authentication is not working.",
        "How do I change the email address linked to my profile?",
        "My account was signed out on every device and I cannot reset the password.",
        "Please delete my old profile and merge it with this account.",
        "The security code never arrives when I try to sign in.",
        "I need to update my phone number for account recovery.",
        "Someone accessed my account without permission.",
        "Can you unlock my account after too many login attempts?",
    ],
    3: [
        "The app crashes when I upload a {format} file larger than {size} MB.",
        "Sync fails with error {code} on my {device}.",
        "The latest version freezes after I open the dashboard.",
        "I cannot connect to the API from the mobile app.",
        "Uploads hang at 90 percent and then fail.",
        "The web page shows a blank screen in {browser}.",
        "Data is not refreshing after I save a record.",
        "The integration returns a timeout error every few minutes.",
        "Push notifications stopped working after the update.",
        "I keep getting error {code} when exporting a report.",
    ],
}

PREFIXES = [
    "",
    "Hi support team, ",
    "Hello, ",
    "Urgent: ",
    "Hey there, ",
    "Thanks for your help. ",
    "Good morning, ",
    "Following up again: ",
    "I need help. ",
]

SUFFIXES = [
    "",
    " Thanks.",
    " Please help.",
    " This is blocking my work.",
    " Can you look into this?",
    " I need a quick fix.",
    " Please respond today.",
    " Any update would help.",
]

PRODUCTS = ["Pro plan", "Starter plan", "annual subscription", "team account", "premium add-on"]
MONTHS = ["January", "March", "June", "September", "November"]
DAYS = ["Monday", "Wednesday", "Friday", "tomorrow", "this weekend"]
FORMATS = ["CSV", "PDF", "ZIP", "XLSX"]
DEVICES = ["iPhone", "Android phone", "Windows laptop", "MacBook", "tablet"]
BROWSERS = ["Chrome", "Firefox", "Safari", "Edge"]
SIZES = ["10", "25", "50", "100", "250"]


def _slots(rng: random.Random) -> dict[str, str]:
    return {
        "order": f"{rng.choice('ABCDEFGH')}{rng.randint(10000, 99999)}",
        "amount": f"{rng.randint(9, 480)}.{rng.randint(0, 99):02d}",
        "amount2": f"{rng.randint(9, 240)}.{rng.randint(0, 99):02d}",
        "product": rng.choice(PRODUCTS),
        "month": rng.choice(MONTHS),
        "days": str(rng.randint(2, 14)),
        "day": rng.choice(DAYS),
        "format": rng.choice(FORMATS),
        "size": rng.choice(SIZES),
        "code": f"E{rng.randint(1000, 9999)}",
        "device": rng.choice(DEVICES),
        "browser": rng.choice(BROWSERS),
    }


def generate_ticket(rng: random.Random, intent: int) -> str:
    if intent not in INTENT_NAMES:
        raise ValueError(f"unknown intent: {intent}")
    template = rng.choice(TEMPLATES[intent])
    text = template.format(**_slots(rng))
    return f"{rng.choice(PREFIXES)}{text}{rng.choice(SUFFIXES)}".strip()


def build_dataset(
    per_class_train: int = 300,
    per_class_test: int = 75,
    seed: int = 42,
) -> dict[str, list]:
    rng = random.Random(seed)
    train, test = [], []
    for intent in INTENT_NAMES:
        for _ in range(per_class_train):
            train.append({"text": generate_ticket(rng, intent), "label": intent})
        for _ in range(per_class_test):
            test.append({"text": generate_ticket(rng, intent), "label": intent})
    rng.shuffle(train)
    rng.shuffle(test)
    return {"train": train, "test": test}
