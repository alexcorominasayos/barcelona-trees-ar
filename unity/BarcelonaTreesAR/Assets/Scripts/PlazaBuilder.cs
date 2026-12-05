using UnityEngine;

// Builds the plaza when the scene starts: two rows of trees along a central walkway,
// each tree with a photo of its leaves on a panel that faces the walkway.
public class PlazaBuilder : MonoBehaviour
{
    public GameObject treePrefab;      // the tree made by hand: trunk, crown and a child called PhotoPanel
    public Texture2D[] photos;         // one photo per tree, dragged from Assets/Photos
    public float rowDistance = 4f;     // distance from the middle of the walkway to each row (metres)
    public float treeSpacing = 6f;     // distance between two neighbouring trees of the same row
    public float panelHeight = 1.2f;   // height of the photo panel; its width follows the photo

    private void Start()
    {
        for (int i = 0; i < photos.Length; i++)
        {
            // Even photos go to the left row (x < 0) and odd photos to the right row (x > 0)
            float x = (i % 2 == 0) ? -rowDistance : rowDistance;
            float z = (i / 2) * treeSpacing;            // integer division: 0, 0, 1, 1, 2, 2...
            Vector3 position = transform.position + new Vector3(x, 0f, z);

            // The panel sits on the tree's local -Z side. Pointing the tree's +Z away from
            // the walkway therefore turns the photo towards the walkway.
            Quaternion rotation = Quaternion.LookRotation(new Vector3(Mathf.Sign(x), 0f, 0f));

            // Make a copy of the prefab as a child of this object, so the Hierarchy stays tidy
            GameObject tree = Instantiate(treePrefab, position, rotation, transform);
            tree.name = photos[i].name;                // e.g. Platanus_x_acerifolia_318931248
            SetPhoto(tree, photos[i]);
        }
    }

    // Shows the photo on the tree's panel and gives the panel the same proportions as the photo
    private void SetPhoto(GameObject tree, Texture2D photo)
    {
        Transform panel = tree.transform.Find("PhotoPanel");
        if (panel == null)
        {
            Debug.LogError("The tree prefab needs a child object called PhotoPanel");
            return;
        }

        // .material gives this tree its own copy of the material, so each panel can show its own photo.
        // _BaseMap is the name of the main texture in URP materials.
        panel.GetComponent<Renderer>().material.SetTexture("_BaseMap", photo);

        float aspect = (float)photo.width / photo.height;    // e.g. 500 x 375 -> 1.33
        panel.localScale = new Vector3(panelHeight * aspect, panelHeight, 1f);
    }
}
