using UnityEngine;

// Keeps a 3D text turned towards the camera, so it can be read from anywhere in the plaza
public class FaceCamera : MonoBehaviour
{
    // LateUpdate runs after every Update, so the camera has already moved in this frame
    private void LateUpdate()
    {
        Camera cam = Camera.main;
        if (cam != null)
        {
            // Same rotation as the camera: the text faces the screen
            transform.rotation = cam.transform.rotation;
        }
    }
}
