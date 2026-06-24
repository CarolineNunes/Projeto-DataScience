from sklearn.neighbors import RadiusNeighborsRegressor

def build_radius_knn(radius=0.10):
    model = RadiusNeighborsRegressor(
        radius=radius,
        weights="distance"
    )
    return model