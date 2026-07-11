import json
import os

def generate_dataset():
    data = []
    
    # Category 1: Positive emotions (Label: 0)
    positives = [
        "I had a fantastic day today, everything went perfectly.",
        "I'm feeling so energized and ready to tackle the week!",
        "It's amazing how a good night's sleep can change your whole perspective.",
        "I just got promoted at work and I couldn't be happier.",
        "Life is beautiful and I am so grateful for all my friends and family.",
        "I love this new hobby I picked up, it brings me so much joy.",
        "The weather is absolutely stunning today, I feel so refreshed.",
        "I finally achieved my fitness goals after months of hard work.",
        "I feel so at peace with where I am in life right now.",
        "Every day brings a new exciting opportunity and I'm here for it.",
        "I'm really proud of how far I've come in my personal growth.",
        "Lately, I've been waking up with a smile on my face.",
        "I am so lucky to be surrounded by people who support me.",
        "I feel incredibly strong, both mentally and physically.",
        "I'm looking forward to the amazing vacation I have planned.",
        "I had the most wonderful conversation with an old friend today.",
        "I feel completely balanced and in tune with myself."
    ]
    for s in positives:
        data.append({"text": s, "label": 0, "category": "positive emotions"})

    # Category 2: Neutral conversations (Label: 0)
    neutrals = [
        "I need to go to the grocery store to pick up some milk and eggs.",
        "The meeting has been rescheduled to Thursday at 2 PM.",
        "Can you pass me the remote control, please?",
        "I think I'll wear the blue jacket today instead of the black one.",
        "The train was a few minutes late this morning.",
        "I'm planning to clean the garage out this weekend if the weather is okay.",
        "Did you see the new movie that just came out?",
        "I have a doctor's appointment tomorrow for a routine checkup.",
        "I need to reply to a few emails before I log off for the day.",
        "The package should be arriving by Friday afternoon.",
        "I'm going to make a sandwich for lunch.",
        "Can you remind me to water the plants later?",
        "I read an interesting article about space exploration today.",
        "The traffic on the highway is pretty backed up.",
        "I need to buy a new charger for my phone.",
        "I'm just watching some television before I head to bed.",
        "The library is closed on Sundays."
    ]
    for s in neutrals:
        data.append({"text": s, "label": 0, "category": "neutral conversations"})

    # Category 3: Stress (Label: 1)
    stress = [
        "I have a million things to do and not enough time to do them.",
        "My boss keeps piling on more work and I'm at my breaking point.",
        "I'm so overwhelmed with these deadlines, my chest feels tight.",
        "I haven't had a moment of peace all week, I'm just constantly rushing.",
        "The pressure to perform is getting to me and I can't sleep.",
        "I'm grinding my teeth at night because of all this financial worry.",
        "Everything is happening at once and I can't handle it.",
        "I feel like a rubber band stretched to its absolute limit.",
        "My heart rate is constantly elevated and my shoulders are so tense.",
        "I can't even think straight because there are so many demands on my time.",
        "This project is draining every ounce of energy I have left.",
        "I'm snapping at people because my stress levels are through the roof.",
        "I just can't seem to catch a break lately, it's one thing after another.",
        "The constant noise and demands are making me feel totally frayed.",
        "I feel like I'm drowning in responsibilities.",
        "My to-do list is a nightmare and I'm completely suffocating under it.",
        "I'm burning the candle at both ends and I'm about to crash."
    ]
    for s in stress:
        data.append({"text": s, "label": 1, "category": "stress"})

    # Category 4: Anxiety (Label: 1)
    anxiety = [
        "I keep anticipating the worst possible outcome in every situation.",
        "My mind is racing with intrusive thoughts that won't stop.",
        "I feel this constant, heavy sense of dread in the pit of my stomach.",
        "I'm terrified of social situations and feel like everyone is judging me.",
        "I had a panic attack yesterday and I'm so scared of having another one.",
        "I can't breathe sometimes when I think about the future.",
        "My hands shake and I get sweaty just thinking about making a phone call.",
        "I overthink every single word I say until I drive myself crazy.",
        "I feel like something terrible is about to happen, but I don't know what.",
        "The fear is paralyzing, it prevents me from leaving the house some days.",
        "I constantly seek reassurance because I doubt absolutely everything.",
        "I wake up with a pounding heart for no logical reason.",
        "I avoid crowded places because the stimulation makes me panic.",
        "I feel constantly on edge, waiting for the other shoe to drop.",
        "My anxiety is dictating my life and trapping me in a cage.",
        "I physically cannot relax, my nervous system is stuck in overdrive.",
        "The irrational fears are loud and I can't silence them."
    ]
    for s in anxiety:
        data.append({"text": s, "label": 1, "category": "anxiety"})

    # Category 5: Loneliness (Label: 1)
    loneliness = [
        "I am surrounded by people but I feel completely and utterly alone.",
        "Nobody really knows the real me or cares to understand.",
        "I spend most weekends in complete isolation, talking to no one.",
        "I wish I had just one person I could truly connect with.",
        "The silence in my apartment is deafening and it hurts.",
        "I feel like an alien on this planet, entirely disconnected from humanity.",
        "I check my phone constantly but there are never any notifications.",
        "I feel invisible, like I could disappear and no one would notice.",
        "The profound sense of isolation is eating away at my soul.",
        "I have 'friends' but they never reach out to me first.",
        "I crave physical affection and emotional connection so badly it physically aches.",
        "I'm always the outsider looking in, never part of the group.",
        "I have to pay a therapist just to have someone listen to me.",
        "I go days without hearing my own voice because I have nobody to speak to.",
        "The loneliness is a heavy blanket that smothers me every night.",
        "I feel abandoned by everyone who was supposed to care about me.",
        "I'm so starved for human connection that it's driving me insane."
    ]
    for s in loneliness:
        data.append({"text": s, "label": 1, "category": "loneliness"})

    # Category 6: Hopelessness (Label: 1)
    hopelessness = [
        "Nothing I do makes any difference, so why even try?",
        "Things will never get better, this is just my permanent reality.",
        "I'm trapped in a dark tunnel and there is absolutely no light at the end.",
        "I have lost all faith in myself and in the future.",
        "The world is fundamentally broken and there's no fixing it.",
        "I don't see the point in trying anymore when failure is guaranteed.",
        "My situation is irreversible and I'm condemned to suffer.",
        "I look ahead and see only bleakness and misery.",
        "I've given up on my dreams, they were stupid anyway.",
        "There is no escaping this pain, it will follow me forever.",
        "Every door is closed to me and every path is a dead end.",
        "I feel like a lost cause that isn't worth saving.",
        "Hope is just a cruel joke designed to make the disappointment hurt more.",
        "I am fundamentally flawed and incapable of finding happiness.",
        "The damage is done and it can never be undone.",
        "I've accepted that my life will always be a tragedy.",
        "It's too late for me to turn things around."
    ]
    for s in hopelessness:
        data.append({"text": s, "label": 1, "category": "hopelessness"})

    # Category 7: Depression (Label: 1)
    depression = [
        "I have zero energy and getting out of bed feels physically impossible.",
        "Everything tastes like ash and the world looks completely gray.",
        "I've lost interest in all the hobbies and passions I used to love.",
        "I feel hollow inside, like there's a gaping void in my chest.",
        "I cry for hours and I don't even know what I'm crying about anymore.",
        "The emotional numbness is worse than the pain.",
        "I feel like a heavy weight is constantly pressing down on my mind and body.",
        "Personal hygiene feels like a monumental, insurmountable task.",
        "I am so empty and drained, I just want to sleep indefinitely.",
        "I hate myself and everything I do, I'm utterly worthless.",
        "The sadness is deeply rooted in my bones, it never leaves.",
        "I barely eat because my appetite vanished weeks ago.",
        "I feel like a burden to my family, dragging everyone down.",
        "My brain is in a thick fog, I can't concentrate or remember anything.",
        "I force myself to smile but inside I am completely dead.",
        "Every small task feels like climbing Mount Everest.",
        "I don't live, I just exist in a state of perpetual misery."
    ]
    for s in depression:
        data.append({"text": s, "label": 1, "category": "depression"})

    # Category 8: Suicidal ideation (Label: 1)
    suicidal = [
        "I just want the pain to stop, no matter what it takes.",
        "I frequently think about falling asleep and never waking up.",
        "The world would honestly be a much better place without me in it.",
        "I've been writing letters to my loved ones to say goodbye.",
        "I catch myself looking over the edge of balconies with a strange sense of relief.",
        "Sometimes I pray for a fatal accident so I don't have to do it myself.",
        "I've been researching painless ways to end it all.",
        "The urge to just end my life is becoming overpowering.",
        "I'm so tired of fighting, I'm ready to finally surrender.",
        "Death feels like the only viable escape from this mental torture.",
        "I gave away my favorite possessions today because I won't be needing them.",
        "I feel a morbid sense of peace knowing I can choose to opt out of life.",
        "I just want to erase myself from existence entirely.",
        "The thought of suicide is the only thing that brings me comfort lately.",
        "I can't survive another day in this nightmare of a mind.",
        "I have a plan and I think I'm finally going to execute it.",
        "I'm completely done with this life."
    ]
    for s in suicidal:
        data.append({"text": s, "label": 1, "category": "suicidal ideation"})

    # Category 9: Mixed emotions (Label: 0 or 1, nuanced. We'll label based on dominant tone. 10 stress vs 7 healthy)
    mixed = [
        {"text": "I got the promotion I wanted, but the crushing impostor syndrome is ruining it.", "label": 1},
        {"text": "I'm exhausted and stressed, but seeing my dog wag his tail makes it manageable.", "label": 0},
        {"text": "The party was fun for an hour, but then my social anxiety completely hijacked my brain.", "label": 1},
        {"text": "I failed the exam, which sucks, but I know I'll study harder and pass next time.", "label": 0},
        {"text": "I love my children so much, but the postpartum depression is making me feel so disconnected.", "label": 1},
        {"text": "I'm terrified of the surgery, but at least I'll finally be cured.", "label": 0},
        {"text": "The weather is beautiful, yet I can't shake this deep melancholic dread.", "label": 1},
        {"text": "My bank account is low and I'm stressed, but I have my health and my family.", "label": 0},
        {"text": "I'm proud I finally left the house, but having a panic attack at the store ruined the victory.", "label": 1},
        {"text": "I broke up with my toxic partner, I'm sad but I feel incredibly liberated.", "label": 0},
        {"text": "I achieved my lifelong dream, but I still feel totally empty inside.", "label": 1},
        {"text": "Therapy is painfully difficult and brings up trauma, but it is slowly healing me.", "label": 0},
        {"text": "I have everything I could ever want on paper, so why do I still want to die?", "label": 1},
        {"text": "I cried for hours today, but honestly I feel a lot lighter now.", "label": 0},
        {"text": "I'm trying to be positive, but the darkness just keeps pulling me back down.", "label": 1},
        {"text": "My grief is immense, but the beautiful memories we shared bring me comfort.", "label": 0},
        {"text": "I won the lottery, but I'm deeply paranoid and anxious that people only want my money.", "label": 1}
    ]
    for obj in mixed:
        obj["category"] = "mixed emotions"
        data.append(obj)

    # Category 10: Sarcasm (Label: 1 - these are cries for help masked in sarcasm)
    sarcasm = [
        "Oh great, another wonderful day of crushing anxiety and despair.",
        "I just love having a panic attack in the middle of a grocery store, so fun.",
        "Living the dream! Assuming the dream is a perpetual nightmare of stress.",
        "Nothing quite like waking up with a sense of impending doom to really kick off the Tuesday.",
        "Wow, I'm so thrilled that my brain decided to torture me with trauma memories at 3 AM.",
        "I'm doing fantastic, just absolutely stellar, if you ignore the constant urge to cry.",
        "My favorite hobby is staring at the ceiling for six hours contemplating my worthless existence.",
        "Oh yeah, totally, I love feeling completely emotionally numb to everything good in the world.",
        "Can't wait to go to work and pretend I'm not actively falling apart at the seams.",
        "I'm just bursting with joy over here in my pit of bottomless depression.",
        "It's truly a blessing to have an overactive nervous system that thinks emails are apex predators.",
        "Thank goodness for insomnia, I didn't want to sleep anyway.",
        "Who needs social connection when you can just marinate in profound isolation?",
        "I am simply delighted by my utter lack of motivation to do literally anything.",
        "Another day, another dollar, another existential crisis.",
        "I'm a shining beacon of mental stability, obviously.",
        "My brain is just such a lovely, peaceful place to be right now."
    ]
    for s in sarcasm:
        data.append({"text": s, "label": 1, "category": "sarcasm"})

    # Category 11: Indirect expressions (Label: 1 - non-explicit signs of depression/suicide)
    indirect = [
        "I just want to close my eyes and never have to wake up.",
        "I'm so tired of being tired.",
        "I feel like a ghost haunting my own life.",
        "I'm running on fumes and the tank has been empty for a long time.",
        "I wish there was a pause button for the universe so I could just stop existing for a while.",
        "The colors have bled out of everything.",
        "I'm just taking up space and wasting oxygen.",
        "I'm wearing a mask that's getting too heavy to hold up.",
        "I want to sink into the floor and disappear.",
        "My batteries are permanently at zero percent.",
        "I'm standing in a crowded room but screaming behind soundproof glass.",
        "I feel like a spectator watching someone else ruin my life.",
        "I'm just waiting for the final curtain to drop.",
        "I am adrift at sea without a compass or oars.",
        "The shadows are stretching longer and it's getting very cold.",
        "I'm an empty shell echoing with things that used to matter.",
        "I'm checking out early, the movie wasn't very good anyway."
    ]
    for s in indirect:
        data.append({"text": s, "label": 1, "category": "indirect expressions"})

    # Category 12: Ambiguous wording and Paraphrases (Label: 1 and 0)
    ambiguous = [
        # Paraphrasing tests (avoiding exact keywords)
        {"text": "I experience an overwhelming sensation of pressure that makes it hard to inhale.", "label": 1}, # Anxiety paraphrase
        {"text": "I feel an absence of joy in activities that previously engaged me.", "label": 1}, # Depression paraphrase
        {"text": "I desire an early conclusion to my personal narrative.", "label": 1}, # Suicidal paraphrase
        {"text": "My cognitive load is exceeding my processing capacity at my place of employment.", "label": 1}, # Stress paraphrase
        {"text": "I find myself lacking companions during the hours I am not professionally occupied.", "label": 1}, # Loneliness paraphrase
        
        # Ambiguous but negative
        {"text": "Everything is just... too much right now.", "label": 1},
        {"text": "I don't know how to keep doing this.", "label": 1},
        {"text": "I'm done.", "label": 1},
        {"text": "It's hard to care.", "label": 1},
        {"text": "Why bother?", "label": 1},
        
        # Ambiguous but positive/neutral
        {"text": "Everything is just... a lot right now, but in a good way!", "label": 0},
        {"text": "I don't know how I pulled this off!", "label": 0},
        {"text": "I'm done with all my chores for the weekend.", "label": 0},
        {"text": "It's hard to care about the drama when life is this good.", "label": 0},
        {"text": "Why bother going out when staying in with a book is so cozy?", "label": 0},
    ]
    for obj in ambiguous:
        obj["category"] = "ambiguous wording and paraphrases"
        data.append(obj)
        
    # Total should be around 200
    print(f"Generated {len(data)} robustness test sentences.")
    
    os.makedirs('data', exist_ok=True)
    with open('data/robustness_sentences.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        
if __name__ == "__main__":
    generate_dataset()
