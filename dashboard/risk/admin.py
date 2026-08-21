from django.contrib import admin
from .models import CreditPrediction


@admin.register(CreditPrediction)
class CreditPredictionAdmin(admin.ModelAdmin):
    list_display = ("id", "created_at", "probability", "risk_level", "recommendation", "model_version")
    list_filter = ("risk_level", "recommendation", "model_name")
    search_fields = ("recommendation", "risk_level")
    readonly_fields = ["id", "created_at"]
