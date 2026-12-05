using UnityEngine;
using UnityEngine.InputSystem;

// Walks the camera around the plaza like a person:
// W A S D to move, and hold the right mouse button to look around.
// It uses the Input System package that comes with the Universal 3D template.
public class FirstPersonController : MonoBehaviour
{
    public float moveSpeed = 4f;      // metres per second
    public float lookSpeed = 0.15f;   // degrees turned per pixel the mouse moves

    private float yaw;     // rotation to the left or right (around the vertical axis)
    private float pitch;   // rotation up or down

    private void Start()
    {
        // Start from the rotation the camera already has in the scene
        Vector3 angles = transform.eulerAngles;
        yaw = angles.y;
        pitch = angles.x > 180f ? angles.x - 360f : angles.x;   // 350 degrees means 10 degrees up
    }

    private void Update()
    {
        Keyboard keyboard = Keyboard.current;
        Mouse mouse = Mouse.current;
        if (keyboard == null || mouse == null) return;    // no keyboard or mouse connected

        // Look around only while the right button is held, so the left button stays free for the UI
        if (mouse.rightButton.isPressed)
        {
            Vector2 delta = mouse.delta.ReadValue();       // pixels moved since the last frame
            yaw += delta.x * lookSpeed;
            pitch -= delta.y * lookSpeed;                  // moving the mouse up looks up
            pitch = Mathf.Clamp(pitch, -60f, 60f);         // do not look further than 60 degrees up or down
            transform.rotation = Quaternion.Euler(pitch, yaw, 0f);
        }

        // Which way the keys push: z forwards or backwards, x right or left
        Vector3 input = Vector3.zero;
        if (keyboard.wKey.isPressed) input.z += 1f;
        if (keyboard.sKey.isPressed) input.z -= 1f;
        if (keyboard.dKey.isPressed) input.x += 1f;
        if (keyboard.aKey.isPressed) input.x -= 1f;

        // Move along the ground: use where the camera looks, but without the up or down part,
        // so looking at the sky and pressing W does not make you fly
        Vector3 forward = transform.forward;
        forward.y = 0f;
        forward.Normalize();
        Vector3 right = transform.right;
        right.y = 0f;
        right.Normalize();

        Vector3 move = (forward * input.z + right * input.x).normalized;
        // Time.deltaTime (seconds since the last frame) keeps the speed the same at any frame rate
        transform.position += move * moveSpeed * Time.deltaTime;
    }
}
