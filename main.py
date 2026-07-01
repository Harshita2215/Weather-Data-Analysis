from src.preprocess import load_data
from src.train import train_model
from src.predict import predict_next_day, plot_results


def main():
    # Load dataset once
    df = load_data("data/city_temperature.csv")

    while True:
        print("\n================ WEATHER PREDICTION SYSTEM ================")

        # ===== Select State =====
        states = sorted(df['State'].unique())
        print("\nAvailable States:\n")
        for i, state in enumerate(states, 1):
            print(f"{i}. {state}")

        try:
            state_choice = int(input("\nSelect State (number): "))
            selected_state = states[state_choice - 1]
        except:
            print("❌ Invalid input. Try again.")
            continue

        # ===== Select City =====
        state_df = df[df['State'] == selected_state]
        cities = sorted(state_df['City'].unique())

        print(f"\nAvailable Cities in {selected_state}:\n")
        for i, city in enumerate(cities, 1):
            print(f"{i}. {city}")

        try:
            city_choice = int(input("\nSelect City (number): "))
            selected_city = cities[city_choice - 1]
        except:
            print("❌ Invalid input. Try again.")
            continue

        print(f"\n✅ Selected: {selected_city}, {selected_state}")

        city_df = state_df[state_df['City'] == selected_city]

        if len(city_df) < 10:
            print("❌ Not enough data for this city.")
            continue

        # ===== Train Model =====
        model, X_test, y_test = train_model(city_df)

        # ===== Predict =====
        prediction = predict_next_day(model, city_df)

        print("\n📊 Model Performance:")
        # (Metrics already printed inside train_model, so optional here)

        print(f"\n🌡️ Predicted Next Day Temperature for {selected_city}: {round(prediction, 2)} °C")

        # ===== Show Graphs =====
        print("\n📈 Showing Graphs...")
        plot_results(model, X_test, y_test, selected_city)

        # ===== Continue or Exit =====
        print("\n--------------------------------------------")
        choice = input("Do you want another prediction? (y/n): ").lower()

        if choice != 'y':
            print("\n👋 Exiting... Thank you for using the system!")
            break


if __name__ == "__main__":
    main()