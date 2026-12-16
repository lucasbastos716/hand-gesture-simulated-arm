# OLD: Run the geometric gesture classifier on live landmark data
# Train ML later on


import math

def landmark_distance(hand, a, b):
    """Calculate 2D distance between two MediaPipe landmarks."""
    dx = hand[a].x - hand[b].x # calculates horizontal difference between the landmarks
    dy = hand[a].y - hand[b].y # calculates vertical difference
    return math.sqrt(dx**2 + dy**2) # uses pythagorean theorem to calculate the straight-line distance


def classify_gesture(hand):
    """
    Rule-based gesture classifier using MediaPipe landmarks.

    Assumes the palm generally faces the camera.
    """

    wrist = 0 # wrist landmark


    fingers = { # fingertip and PIP joint landmark pairs
        "index": (8, 6),
        "middle": (12, 10),
        "ring": (16, 14),
        "pinky": (20, 18)
    }

    extended = {} # empty dict to store finger extension states (Bool)

    # MAIN 4: Determine whether each finger is extended
    # An extended fingertip should be farther from the wrist
    # than its corresponding PIP joint.
    for finger, (tip, pip) in fingers.items():
        tip_distance = landmark_distance(hand, tip, wrist)
        joint_distance = landmark_distance(hand, pip, wrist)

        extended[finger] = tip_distance > joint_distance + 0.015

    # THUMB: Determine whether the thumb is extended sideways
    # Landmark 4 = thumb tip
    # Landmark 5 = index finger MCP
    # Landmarks 5 and 17 approximate palm width.
    palm_width = landmark_distance(hand, 5, 17)
    thumb_distance = landmark_distance(hand, 4, 5)

    thumb = thumb_distance > palm_width * 0.45

    # A thumbs-up also needs the thumb tip above its MCP joint
    thumbs_up = thumb and (
        hand[4].y < hand[2].y - 0.03
    )

    # Extract individual finger states
    index = extended["index"]
    middle = extended["middle"]
    ring = extended["ring"]
    pinky = extended["pinky"]

    # Print states while debugging
    print(
        f"Index: {index}, Middle: {middle}, "
        f"Ring: {ring}, Pinky: {pinky}, "
        f"Thumb: {thumb}, Thumbs up: {thumbs_up}"
    )

    # Classify gestures
    if index and middle and ring and pinky and thumb:
        return "OPEN PALM"

    elif not index and not middle and not ring and not pinky and thumbs_up:
        return "THUMBS UP"

    elif not index and not middle and not ring and not pinky and not thumb:
        return "FIST"

    elif index and not middle and not ring and not pinky:
        return "POINT"

    elif index and middle and not ring and not pinky:
        return "VICTORY"

    else:
        return "UNKNOWN"


# NOTES: fingers.items() returns each dictionary entry as key-value pair (i.e., finger="index", tip = 8, pip = 6, onward)
# NOTES: for calculation: suppose fingertip Y = 0.25 and PIP joint Y = 0.45; condition becomes 0.25<0.45-0.015 = 0.25<0.435 = True, index finger considered as extended.
# threshold exists to establish minimum extension threshold, so slight differences do not affect outcome. Difference needs to be significant.