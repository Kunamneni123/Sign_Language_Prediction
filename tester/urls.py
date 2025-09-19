from django.urls import path
from . import views

urlpatterns = [
    path('predict/', views.PredictSignView.as_view(), name='predict'),
    path('', views.index, name='index'),
]