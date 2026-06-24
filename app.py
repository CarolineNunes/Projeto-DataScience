import streamlit as st
import pandas as pd
import numpy as np

from geopy.geocoders import Nominatim
from sklearn.neighbors import RadiusNeighborsRegressor

from src.utils.data_loader import load_data
from src.utils.feature_engineering import prepare_features


@st.cache_data
def carregar_base():
    path = "data/raw/sao-paulo-properties-april-2019.csv"
    df = load_data(path)
    X, y = prepare_features(df)
    return X, y


@st.cache_resource
def treinar_modelo():
    X, y = carregar_base()

    model = RadiusNeighborsRegressor(
        radius=0.30,
        weights="distance"
    )

    model.fit(X, y)

    return model


def buscar_lat_long(endereco):
    geolocator = Nominatim(user_agent="projeto_data_science")

    location = geolocator.geocode(
        endereco + ", São Paulo, Brasil"
    )

    if location is None:
        return None, None

    return location.latitude, location.longitude


st.title("Estimador de Preço por m²")
st.write("Modelo usando Radius Neighbors Regressor")

endereco = st.text_input("Digite o endereço do imóvel")

size = st.number_input("Área do imóvel em m²", min_value=1, value=50)
rooms = st.number_input("Quartos", min_value=0, value=2)
toilets = st.number_input("Banheiros", min_value=0, value=1)
suites = st.number_input("Suítes", min_value=0, value=0)
parking = st.number_input("Vagas de garagem", min_value=0, value=1)

if st.button("Estimar preço"):
    if endereco.strip() == "":
        st.error("Digite um endereço.")
    else:
        lat, lon = buscar_lat_long(endereco)

        if lat is None:
            st.error("Não consegui localizar esse endereço.")
        else:
            model = treinar_modelo()

            entrada = pd.DataFrame([{
                "Latitude": lat,
                "Longitude": lon,
                "Size": size,
                "Rooms": rooms,
                "Toilets": toilets,
                "Suites": suites,
                "Parking": parking
            }])

            pred_m2 = model.predict(entrada)[0]

            if np.isnan(pred_m2):
                st.warning("Não encontrei imóveis vizinhos dentro do raio definido.")
            else:
                preco_estimado = pred_m2 * size

                st.success("Estimativa gerada!")

                st.write(f"Latitude: {lat}")
                st.write(f"Longitude: {lon}")
                st.metric("Valor estimado do m²", f"R$ {pred_m2:,.2f}")
                st.metric("Preço estimado do imóvel", f"R$ {preco_estimado:,.2f}")