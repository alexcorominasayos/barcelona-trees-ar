using UnityEngine;

// Smooths the movement of the label when it is attached to a tracked image.
// Vuforia recalculates where the image is in every frame, with a small error, so the image "shakes".
// Instead of jumping to each new position, the label slides part of the way there in every frame.
// Put it on the TreeLabel prefab, next to FaceCamera.
public class SmoothFollow : MonoBehaviour
{
    [Range(1f, 30f)] public float smoothing = 8f;   // higher = follows faster, but shakes more

    private Renderer labelRenderer;
    private Vector3 smoothedPosition;
    private bool hasPosition;   // false = the next frame jumps straight to the spot, without sliding

    private void Awake()
    {
        labelRenderer = GetComponent<Renderer>();
    }

    // OnEnable runs every time the label is shown again (SetActive(true) after each Identify)
    private void OnEnable()
    {
        hasPosition = false;
    }

    // LateUpdate runs after Vuforia has moved the image in this frame
    private void LateUpdate()
    {
        // Only smooth when the label hangs from something (the LabelSpot) and Vuforia is showing it
        if (transform.parent == null || !labelRenderer.enabled)
        {
            hasPosition = false;   // when the image comes back, start again from its new place
            return;
        }

        Vector3 target = transform.parent.position;   // where the spot is now (it shakes)
        if (!hasPosition)
        {
            smoothedPosition = target;
            hasPosition = true;
        }

        // Lerp moves a fraction of the way from the old position to the new one.
        // Multiplying by Time.deltaTime makes it behave the same at any number of frames per second.
        smoothedPosition = Vector3.Lerp(smoothedPosition, target, smoothing * Time.deltaTime);
        transform.position = smoothedPosition;
    }
}
