from django.urls import path

from . import views


app_name = "risk"

urlpatterns = [
    path("", views.landing, name="landing"),
    path("predict/", views.predict_view, name="predict"),
    path("batch/", views.batch_predict, name="batch"),
    path("history/", views.history, name="history"),
    path("analytics/", views.analytics, name="analytics"),
    path("model-stats/", views.model_stats, name="model_stats"),
]
