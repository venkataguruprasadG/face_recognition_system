print("Choose recognition mode:")
print("1. LBPH (Classical ML)")
print("2. TensorFlow CNN (Deep Learning)")

choice = input("Enter choice (1/2): ")

if choice == "1":
    import recognize_lbph
elif choice == "2":
    import recognize_tf
else:
    print("Invalid choice")
