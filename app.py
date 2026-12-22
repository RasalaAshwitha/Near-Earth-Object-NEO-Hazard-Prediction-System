import base64
import json
import math
import random

import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Asteroid Watch", page_icon="☄️", layout="wide")

MOON_KM = 384_400
PRESETS = {  # diameter (km), velocity (km/h), miss distance (km)
    "Small and distant": (0.05, 44000.0, 37_000_000.0),
    "Big and fast": (0.50, 70000.0, 30_000_000.0),
}


@st.cache_resource
def load_files():
    model = tf.keras.models.load_model("ann_model.keras", compile=False)
    preprocessor = joblib.load("preprocessor.pkl")
    with open("config.json") as f:
        config = json.load(f)
    return model, preprocessor, config


model, preprocessor, config = load_files()


def set_inputs(diameter, velocity, miss):
    st.session_state.update(diameter=diameter, velocity=velocity, miss=miss)


def surprise():
    set_inputs(round(10 ** random.uniform(-2, 0.3), 3),
               float(random.randrange(5000, 150000, 1000)),
               float(random.randrange(500_000, 74_000_000, 500_000)))


if "diameter" not in st.session_state:
    set_inputs(*PRESETS["Small and distant"])

with st.sidebar:
    st.header("Design your asteroid")
    for name, values in PRESETS.items():
        st.button(name, on_click=set_inputs, args=values)
    st.button("Surprise me", on_click=surprise)
    diameter = st.number_input("Smallest estimated width (km)", 0.001, 37.0, step=0.01,
                               format="%.3f", key="diameter")
    velocity = st.number_input("Speed (km/h)", 0.0, 250000.0, step=1000.0, key="velocity")
    miss = st.number_input("Closest distance from Earth (km)", 10000.0, 75_000_000.0,
                           step=500000.0, key="miss")

# The dataset links these three values, so width alone fixes the other two
diameter_max = diameter * 5 ** 0.5
magnitude = -5 * math.log10(diameter / 2658)

row = pd.DataFrame([{
    "est_diameter_min": diameter,
    "est_diameter_max": diameter_max,
    "relative_velocity": velocity,
    "miss_distance": miss,
    "orbiting_body": "Earth",
    "sentry_object": False,
    "absolute_magnitude": magnitude,
}])[config["columns"]]
score = float(model.predict(preprocessor.transform(row), verbose=0)[0][0])
hazard = score >= config["threshold"]
colour = "#FF6B57" if hazard else "#5EE6A8"

def background_css():
    rnd = random.Random(3)
    stars = "".join(f'<circle cx="{rnd.randint(0, 1600)}" cy="{rnd.randint(0, 900)}" '
                    f'r="{rnd.choice([0.7, 1, 1.5, 2])}" fill="#fff" opacity="{rnd.choice([0.3, 0.5, 0.8])}"/>'
                    for _ in range(260))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
<defs><radialGradient id="n"><stop offset="0" stop-color="#6C4BD1" stop-opacity=".45"/>
<stop offset="1" stop-color="#6C4BD1" stop-opacity="0"/></radialGradient></defs>
<rect width="1600" height="900" fill="#0B1026"/>
<ellipse cx="1250" cy="220" rx="600" ry="380" fill="url(#n)"/>
<ellipse cx="420" cy="720" rx="520" ry="300" fill="url(#n)"/>
{stars}<circle cx="1500" cy="1330" r="540" fill="#1D4E89"/></svg>'''
    data = base64.b64encode(svg.encode()).decode()
    return f'''<style>
.stApp {{background: url("data:image/svg+xml;base64,{data}") center / cover fixed;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stSidebar"] {{background: rgba(22, 29, 63, .88);}}
.stApp h2, .stApp h3, [data-testid="stWidgetLabel"] p, [data-testid="stMetric"] *,
[data-testid="stCaptionContainer"] *, [data-testid="stAlert"] * {{color: #E8ECFF !important;}}
</style>'''


st.markdown(background_css(), unsafe_allow_html=True)
st.markdown("""<style>
.block-container {padding: 2.8rem 2rem 0 2rem;}
h3 {padding: 0 0 .4rem 0;}
[data-testid="stMetricValue"] {font-size: 1.5rem;}
</style>""", unsafe_allow_html=True)

st.subheader("☄️ Asteroid Watch")
if hazard:
    st.error("**Hazardous.** The model flags this asteroid for a closer look.")
else:
    st.success("**Not hazardous.** The model does not flag this asteroid.")

a, b, c, d = st.columns(4)
a.metric("Model score", f"{score:.3f}", help=f"Flagged from {config['threshold']:.3f}")
b.metric("Moon distances away", f"{miss / MOON_KM:,.1f}")
c.metric("Time to cover that", f"{miss / velocity / 24:,.1f} days" if velocity else "Never")
d.metric("Brightness (H)", f"{magnitude:.1f}", help="Lower means bigger and brighter")


def scene_svg():
    # log scale: the Moon and very distant asteroids both stay visible
    def x(km):
        low, high = math.log10(10000), math.log10(75_000_000)
        return 90 + 850 * (math.log10(km) - low) / (high - low)

    stars = random.Random(7)
    sky = "".join(f'<circle cx="{stars.randint(0, 1000)}" cy="{stars.randint(0, 180)}" '
                  f'r="{stars.choice([0.6, 1, 1.4])}" fill="#E8ECFF" opacity="0.6"/>' for _ in range(80))
    size = max(5, min(28, 14 + 9 * math.log10(diameter)))
    ax = x(miss)

    width_m = diameter * 1000
    sizes = {"Football field": 105, "Eiffel Tower": 330, "Burj Khalifa": 828, "Your asteroid": width_m}
    largest = max(sizes.values())
    bars = ""
    for i, (name, metres) in enumerate(sizes.items()):
        y = 205 + i * 28
        fill = colour if name == "Your asteroid" else "#8D97C4"
        bars += (f'<text x="20" y="{y + 12}" fill="#E8ECFF">{name}</text>'
                 f'<rect x="140" y="{y}" width="{max(3, 720 * metres / largest):.0f}" height="16" rx="4" fill="{fill}"/>'
                 f'<text x="980" y="{y + 12}" fill="#E8ECFF" text-anchor="end">{metres:,.0f} m</text>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 320" font-family="sans-serif" font-size="14">
<rect width="1000" height="320" rx="14" fill="#060A1C"/>{sky}
<line x1="50" y1="95" x2="950" y2="95" stroke="#4A568F" stroke-dasharray="3 6"/>
<circle cx="45" cy="95" r="30" fill="#4DA3FF"/><text x="45" y="148" fill="#E8ECFF" text-anchor="middle">Earth</text>
<circle cx="{x(MOON_KM)}" cy="95" r="9" fill="#C9CEDF"/><text x="{x(MOON_KM)}" y="126" fill="#C9CEDF" text-anchor="middle">Moon</text>
<circle cx="{ax}" cy="95" r="{size + 8}" fill="{colour}" opacity="0.25"/>
<circle cx="{ax}" cy="95" r="{size}" fill="{colour}"/>
<text x="{min(ax, 930)}" y="45" fill="{colour}" text-anchor="middle">Your asteroid</text>
<text x="500" y="170" fill="#8D97C4" text-anchor="middle">Closest approach (distances compressed to fit)</text>
<line x1="20" y1="188" x2="980" y2="188" stroke="#27305C"/>{bars}</svg>'''


# The picture shrinks with the window height, so the page does not need scrolling
picture = base64.b64encode(scene_svg().encode()).decode()
st.markdown(f'<img src="data:image/svg+xml;base64,{picture}" alt="Flyby distance and size comparison" '
            'style="width:100%; height:calc(100vh - 370px); min-height:200px; object-fit:contain;">',
            unsafe_allow_html=True)
st.caption("Student project on NASA data, not a real warning. The score is not a calibrated probability.")
