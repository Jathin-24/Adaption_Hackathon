from adaption import Adaption

client = Adaption()

response = client.autoscientist.list_models()
for model in response.models:
    print(model.id, model.api_model_size, model.methods, model.training_types)