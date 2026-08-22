from django.urls import path

from . import views


app_name = "risk"

urlpatterns = [
    path("", views.landing, name="landing"),
    path("predict/", views.predict_view, name="predict"),
    path("batch/", views.batch_predict, name="batch"),
    path("batch/save-progress/<str:job_id>/", views.batch_save_progress, name="batch_save_progress"),
    path("history/", views.history, name="history"),
    path("wipe/", views.wipe_predictions, name="wipe"),
    path("analytics/", views.analytics, name="analytics"),
    path("model-stats/", views.model_stats, name="model_stats"),
]
